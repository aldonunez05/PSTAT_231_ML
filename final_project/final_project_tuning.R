# Final project: model fitting and tuning, run outside the .Rmd so knitting is fast.
# Run from the project root:  Rscript final_project_tuning.R
# Saves results to final_project_results/, which final_project.Rmd loads.

library(tidyverse)
library(tidymodels)
library(themis)
tidymodels_prefer()

source("final_project_prep.R")
out <- "final_project_results"
dir.create(out, showWarnings = FALSE)

# ------------------------------------------------------------------ data ----
jobs <- load_jobs()
model_data <- jobs %>% select(job_id, fraudulent, all_of(predictor_vars))

set.seed(231)
jobs_split <- initial_split(model_data, prop = 0.75, strata = fraudulent)
jobs_train <- training(jobs_split)
jobs_folds <- vfold_cv(jobs_train, v = 5, strata = fraudulent)
write_rds(jobs_split, file.path(out, "jobs_split.rds"))
write_rds(jobs_folds, file.path(out, "jobs_folds.rds"))

# ---------------------------------------------------------------- recipe ----
jobs_recipe <- recipe(fraudulent ~ ., data = jobs_train) %>%
  update_role(job_id, new_role = "id") %>%
  step_log(ends_with("_words"), n_urls, offset = 1) %>%
  step_other(industry, job_function, country, required_education,
             threshold = 0.005, other = "Other (lumped)") %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_upsample(fraudulent, over_ratio = 0.5, seed = 231)
write_rds(jobs_recipe, file.path(out, "jobs_recipe.rds"))

jobs_metrics <- metric_set(roc_auc, pr_auc, accuracy, sensitivity, specificity)
ctrl <- control_grid(save_workflow = FALSE, verbose = FALSE)

run <- function(name, expr) {
  t0 <- Sys.time()
  res <- expr
  message(sprintf("%-8s done in %.1f min", name,
                  as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  # Drop stored warning back-traces: they capture whole environments and make
  # the saved file huge (>100 MB), without being needed later
  res$.notes <- map(res$.notes, ~ select(.x, -any_of("trace")))
  write_rds(res, file.path(out, paste0(name, "_tune.rds")))
  res
}

# ------------------------------------------------- 1. logistic regression ----
log_wf <- workflow() %>%
  add_recipe(jobs_recipe) %>%
  add_model(logistic_reg() %>% set_engine("glm"))

set.seed(231)
log_res <- run("log", fit_resamples(log_wf, jobs_folds, metrics = jobs_metrics,
                                    control = control_resamples()))

# -------------------------------------------------------- 2. elastic net ----
en_wf <- workflow() %>%
  add_recipe(jobs_recipe) %>%
  add_model(logistic_reg(penalty = tune(), mixture = tune()) %>%
              set_engine("glmnet"))
en_grid <- grid_regular(penalty(range = c(-5, -0.5)),
                        mixture(range = c(0, 1)), levels = 8)
set.seed(231)
en_res <- run("en", tune_grid(en_wf, jobs_folds, grid = en_grid,
                              metrics = jobs_metrics, control = ctrl))

# ---------------------------------------------------------------- 3. KNN ----
knn_wf <- workflow() %>%
  add_recipe(jobs_recipe) %>%
  add_model(nearest_neighbor(neighbors = tune()) %>%
              set_engine("kknn") %>% set_mode("classification"))
knn_grid <- grid_regular(neighbors(range = c(5, 150)), levels = 8)
set.seed(231)
knn_res <- run("knn", tune_grid(knn_wf, jobs_folds, grid = knn_grid,
                                metrics = jobs_metrics, control = ctrl))

# ------------------------------------------------------- 4. random forest ----
rf_wf <- workflow() %>%
  add_recipe(jobs_recipe) %>%
  add_model(rand_forest(mtry = tune(), min_n = tune(), trees = 500) %>%
              set_engine("ranger", importance = "impurity", num.threads = 8) %>%
              set_mode("classification"))
rf_grid <- grid_regular(mtry(range = c(3, 40)),
                        min_n(range = c(2, 40)), levels = 5)
set.seed(231)
rf_res <- run("rf", tune_grid(rf_wf, jobs_folds, grid = rf_grid,
                              metrics = jobs_metrics, control = ctrl))

# ------------------------------------------------------- 5. boosted trees ----
bt_wf <- workflow() %>%
  add_recipe(jobs_recipe) %>%
  add_model(boost_tree(trees = tune(), learn_rate = tune(),
                       tree_depth = tune()) %>%
              set_engine("xgboost", nthread = 8) %>%
              set_mode("classification"))
bt_grid <- grid_regular(trees(range = c(200, 1500)),
                        learn_rate(range = c(-2.5, -0.5)),
                        tree_depth(range = c(2, 8)), levels = 4)
set.seed(231)
bt_res <- run("bt", tune_grid(bt_wf, jobs_folds, grid = bt_grid,
                              metrics = jobs_metrics, control = ctrl))

# ------------------------------------------------------- best model ----
wfs <- list(log = log_wf, en = en_wf, knn = knn_wf, rf = rf_wf, bt = bt_wf)
results <- list(log = log_res, en = en_res, knn = knn_res, rf = rf_res, bt = bt_res)

best_cv <- imap_dfr(results, ~ show_best(.x, metric = "roc_auc", n = 1) %>%
                      select(mean, std_err) %>% mutate(model = .y))
best_name <- best_cv$model[which.max(best_cv$mean)]
message("Best model by CV ROC AUC: ", best_name)

final_wf <- if (best_name == "log") {
  wfs$log
} else {
  finalize_workflow(wfs[[best_name]],
                    select_best(results[[best_name]], metric = "roc_auc"))
}

# Out-of-fold predictions on the training set, used to choose a threshold
# without touching the test set
set.seed(231)
final_oof <- fit_resamples(final_wf, jobs_folds, metrics = jobs_metrics,
                           control = control_resamples(save_pred = TRUE))
write_rds(collect_predictions(final_oof), file.path(out, "best_oof_preds.rds"))

# Fit on all training data, evaluate once on the test set
set.seed(231)
final_fit <- last_fit(final_wf, jobs_split, metrics = jobs_metrics)
write_rds(final_fit, file.path(out, "final_fit.rds"))
write_rds(best_name, file.path(out, "best_name.rds"))

# Also fit the elastic net on the full training set, for its coefficients
en_final <- finalize_workflow(en_wf, select_best(en_res, metric = "roc_auc")) %>%
  fit(jobs_train)
write_rds(tidy(en_final), file.path(out, "en_coefs.rds"))

message("All done.")
