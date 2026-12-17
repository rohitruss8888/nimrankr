test_that("nim_rerank sorts passages by descending logit and applies top_k", {
  passages <- c(
    "Use shiny::runApp() to launch a local interactive web app.",
    "roxygen2 generates Rd documentation and NAMESPACE files for R packages.",
    "httr2 builds HTTP requests, handles retries, and parses JSON responses in R."
  )

  mock_body <- list(
    rankings = list(
      list(index = 0L, logit = -3.697935),
      list(index = 1L, logit = -3.432057),
      list(index = 2L, logit = -3.692863)
    )
  )

  httr2::local_mocked_responses(function(req) {
    httr2::response_json(status = 200L, body = mock_body)
  })

  res <- nim_rerank(
    "How do I generate documentation in an R package?",
    passages,
    token = "nvapi-test"
  )
  expect_equal(res$passage_id, c(2L, 3L, 1L))
  expect_equal(res$rank, c(1L, 2L, 3L))
  expect_equal(res$logit, c(-3.432057, -3.692863, -3.697935), tolerance = 1e-4)

  top1 <- nim_rerank(
    "How do I generate documentation in an R package?",
    passages,
    top_k = 1L,
    token = "nvapi-test"
  )
  expect_equal(nrow(top1), 1L)
  expect_equal(top1$passage_id, 2L)
})

test_that("nim_rerank fails cleanly when NVIDIA_API_KEY is missing", {
  withr::local_envvar(list(NVIDIA_API_KEY = ""))
  expect_error(nim_rerank("query", "passage"), "No NVIDIA API key found")
})
