#' Generate an LLM response with NVIDIA NIM Chat Completions
#'
#' @param prompt User prompt or question.
#' @param system Optional system instruction.
#' @param model NVIDIA NIM chat model ID. Defaults to
#'   `"meta/llama-3.3-70b-instruct"`.
#' @param temperature Sampling temperature (0 = deterministic).
#' @param max_tokens Maximum tokens to generate.
#' @param base_url Chat completions endpoint URL.
#' @param token NVIDIA API key (`nvapi-...`). Defaults to `NVIDIA_API_KEY`.
#'
#' @return Character scalar containing the assistant's reply.
#' @export
nim_chat <- function(prompt,
                     system = "You are a helpful, accurate assistant.",
                     model = "nvidia/nemotron-3.5-super-vl-120b-a12b",
                     temperature = 0.2,
                     max_tokens = 1024L,
                     base_url = "https://integrate.api.nvidia.com/v1/chat/completions",
                     token = Sys.getenv("NVIDIA_API_KEY", unset = ""))  {
  stopifnot(is.character(prompt), length(prompt) == 1L, nzchar(prompt))
  if (!nzchar(token)) {
    stop("No NVIDIA API key found. Set `NVIDIA_API_KEY` or pass `token`.", call. = FALSE)
  }

  messages <- list(
    list(role = "system", content = system),
    list(role = "user", content = prompt)
  )

  resp <- httr2::request(base_url) |>
    httr2::req_headers(
      Authorization = paste("Bearer", token),
      Accept = "application/json",
      `Content-Type` = "application/json"
    ) |>
    httr2::req_body_json(list(
      model = model,
      messages = messages,
      temperature = temperature,
      max_tokens = as.integer(max_tokens)
    )) |>
    httr2::req_error(body = function(resp) {
      paste0("NVIDIA NIM Chat API error (", httr2::resp_status(resp), "): ", httr2::resp_body_string(resp))
    }) |>
    httr2::req_perform() |>
    httr2::resp_body_json()

  resp$choices[[1]]$message$content
}

#' Answer a question using Retrieval-Augmented Generation (Rerank + LLM)
#'
#' Reranks candidate documents with `nim_rerank()`, selects the `top_k` most
#' relevant passages, and prompts `nim_chat()` to answer strictly from that context.
#'
#' @param question Character scalar user question.
#' @param documents Character vector of knowledge-base passages/chunks.
#' @param top_k Number of top reranked passages to pass into the LLM context.
#' @param rerank_model NVIDIA NIM reranking model ID.
#' @param chat_model NVIDIA NIM chat/LLM model ID.
#' @param token NVIDIA API key (`nvapi-...`). Defaults to `NVIDIA_API_KEY`.
#'
#' @return A list with elements `answer` (character scalar) and `sources`
#'   (`data.frame` returned by `nim_rerank()`).
#' @export
nim_rag <- function(question,
                    documents,
                    top_k = 3L,
                    rerank_model = "nvidia/nemotron-3.5-rerank-1b",
                    chat_model = "nvidia/nemotron-3.5-super-vl-120b-a12b",
                    token = Sys.getenv("NVIDIA_API_KEY", unset = ""))  {
  ranked <- nim_rerank(
    query = question,
    passages = documents,
    model = rerank_model,
    top_k = top_k,
    token = token
  )

  context_blocks <- sprintf("[Source %d] %s", ranked$passage_id, ranked$passage)
  context_text <- paste(context_blocks, collapse = "\n\n")

  system_prompt <- paste(
    "Answer the user's question using ONLY the provided context passages.",
    "Cite sources inline like [Source 1]. If the answer is not in the context,",
    "say you do not have enough information."
  )

  user_prompt <- paste0(
    "Context:\n", context_text,
    "\n\nQuestion: ", question
  )

  answer <- nim_chat(
    prompt = user_prompt,
    system = system_prompt,
    model = chat_model,
    temperature = 0.1,
    token = token
  )

  list(answer = answer, sources = ranked)
}
