//! How a text is written for EmbeddingGemma. The model was trained with these
//! labels; a search and a passage are written differently.
//!
//! [`crate::GgufEmbedder`] embeds a text as it is given, for any model, so a
//! caller that loads EmbeddingGemma writes its texts with these functions
//! first. Vector size and similarity cut-off stay the caller's choice.
//!
//! EmbeddingGemma 2 uses the same labels; its model card is at
//! <https://huggingface.co/google/embeddinggemma-2>.

/// Names how a vector is made: the strings below, and how
/// [`crate::GgufEmbedder`] turns them into a vector (start token added, cut
/// at `n_ctx` tokens with the end token kept, mean of all tokens, first
/// `dimension` numbers, scaled to length 1). Store it with the vectors,
/// together with the model file and the size: vectors made another way cannot
/// be compared. A change to any of these needs a new name. A caller that sets
/// its own `n_ctx` adds that too.
///
/// `labels-2` keeps the end token of a text over `n_ctx` (`labels-1` dropped
/// it). Texts under `n_ctx` get the same vectors as before; only vectors of
/// over-long texts change, so vectors named `labels-1` must not be mixed with
/// them.
pub const FORMAT: &str = "labels-2";

/// A search.
pub fn query_text(text: &str) -> String {
    format!("task: search result | query: {text}")
}

/// A passage, with the title of the document it is from (may be empty).
pub fn document_text(title: &str, text: &str) -> String {
    let title = match title.trim() {
        "" => "none",
        title => title,
    };
    format!("title: {title} | text: {text}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llama_cpp_2::context::params::LlamaPoolingType;

    /// Stored vectors depend on all of this. If a line here has to change,
    /// `FORMAT` needs a new name.
    #[test]
    fn labels_2_is_exactly_this() {
        assert_eq!(FORMAT, "labels-2");
        assert_eq!(query_text("ferns"), "task: search result | query: ferns");
        assert_eq!(document_text(" Garden ", "Water the ferns"), "title: Garden | text: Water the ferns");
        assert_eq!(document_text(" ", "Water the ferns"), "title: none | text: Water the ferns");

        let config = crate::GgufEmbedderConfig::new(768);
        assert_eq!(config.n_ctx, 2048);
        let context = crate::GgufEmbedder::ctx_params(config.n_ctx, config.max_seqs);
        assert_eq!(context.pooling_type(), LlamaPoolingType::Mean);
        assert_eq!(crate::truncate_and_normalize(vec![3.0, 4.0, 9.0], 2), [0.6, 0.8]);
    }
}
