#' Rerank passages with NVIDIA NeMo Retriever Reranking NIM
#'
#' Sends a query and candidate passages to NVIDIA's reranking endpoint and
#' returns a `data.frame` ordered by descending relevance logit.
#'
#' @param query Character scalar search query.
#' @param passages Character vector of candidate passages.
#' @param model Reranking model ID. Defaults to `"nvidia/nemotron-3.5-rerank-1b"`.
#' @param top_k Optional integer maximum number of top passages to return.
#' @param truncate Truncation strategy: `"NONE"` (API default) or `"END"`.
#' @param base_url Optional full endpoint URL override. Defaults to
#'   `"https://ai.api.nvidia.com/v1/retrieval/{model}/reranking"`.
#' @param token NVIDIA API key (`nvapi-...`). Defaults to `NVIDIA_API_KEY`.
#'
#' @return A `data.frame` with columns `rank`, `passage_id`, `logit`, and `passage`.
#' @export
nim_rerank <- function(query,
                       passages,
                       model = "nvidia/nemotron-3.5-rerank-1b",
                       top_k = NULL,
                       truncate = c("NONE", "END"),
                       base_url = NULL,
                       token = Sys.getenv("NVIDIA_API_KEY", unset = "")) {
  stopifnot(is.character(query), length(query) == 1L, nzchar(query))
  stopifnot(is.character(passages), length(passages) >= 1L)
  truncate <- match.arg(truncate)

  if (!nzchar(token)) {
    stop("No NVIDIA API key found. Set `NVIDIA_API_KEY` or pass `token`.", call. = FALSE)
  }

  url <- base_url %||% paste0("https://ai.api.nvidia.com/v1/retrieval/", model, "/reranking")

  body <- list(
    model = model,
    query = list(text = query),
    passages = lapply(passages, function(p) list(text = p)),
    truncate = truncate
  )

  resp <- httr2::request(url) |>
    httr2::req_headers(
      Authorization = paste("Bearer", token),
      Accept = "application/json",
      `Content-Type` = "application/json"
    ) |>
    httr2::req_body_json(body) |>
    httr2::req_error(body = function(resp) {
      paste0("NVIDIA NIM API error (", httr2::resp_status(resp), "): ", httr2::resp_body_string(resp))
    }) |>
    httr2::req_perform() |>
    httr2::resp_body_json()

  if (is.null(resp$rankings) || length(resp$rankings) == 0L) {
    return(data.frame(
      rank = integer(0),
      passage_id = integer(0),
      logit = numeric(0),
      passage = character(0),
      stringsAsFactors = FALSE
    ))
  }

  ids <- vapply(resp$rankings, function(item) as.integer(item$index) + 1L, integer(1))
  logits <- vapply(resp$rankings, function(item) as.numeric(item$logit), numeric(1))

  out <- data.frame(
    passage_id = ids,
    logit = logits,
    passage = passages[ids],
    stringsAsFactors = FALSE
  )
  out <- out[order(-out$logit), , drop = FALSE]

  if (!is.null(top_k)) {
    k <- max(0L, min(as.integer(top_k), nrow(out)))
    out <- out[seq_len(k), , drop = FALSE]
  }

  out$rank <- seq_len(nrow(out))
  rownames(out) <- NULL
  out[, c("rank", "passage_id", "logit", "passage"), drop = FALSE]
}

`%||%` <- function(x, y) if (is.null(x) || length(x) == 0L) y else x
