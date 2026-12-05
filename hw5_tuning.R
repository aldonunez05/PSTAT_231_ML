# Homework 5: model tuning, run outside the .Rmd so knitting is fast.
# Run from the project root:  Rscript hw5_tuning.R
# Saves tuning results to hw5_results/ which homework-5.Rmd loads.

library(tidyverse)
library(tidymodels)
library(janitor)
tidymodels_prefer()

dir.create("hw5_results", showWarnings = FALSE)

# ---------------------------------------------------------------- Pokemon ----
set.seed(231)

pokemon <- read_csv("data/Pokemon.csv") %>%
  clean_names() %>%
  mutate(type_1 = fct_lump_n(factor(type_1), n = 6, other_level = "Other"),
         legendary = factor(legendary),
         generation = factor(generation))

pokemon_split <- initial_split(pokemon, prop = 0.75, strata = type_1)
pokemon_train <- training(pokemon_split)
pokemon_folds <- vfold_cv(pokemon_train, v = 5, strata = type_1)

pokemon_recipe <- recipe(type_1 ~ legendary + generation + sp_atk + attack +
                           speed + defense + hp + sp_def,
                         data = pokemon_train) %>%
  step_dummy(legendary, generation) %>%
  step_normalize(all_predictors())

# Elastic net
en_spec <- multinom_reg(penalty = tune(), mixture = tune()) %>%
  set_engine("glmnet") %>%
  set_mode("classification")

en_wflow <- workflow() %>% add_model(en_spec) %>% add_recipe(pokemon_recipe)

en_grid <- grid_regular(penalty(range = c(0.01, 3), trans = identity_trans()),
                        mixture(range = c(0, 1)),
                        levels = 10)

en_tune <- tune_grid(en_wflow, resamples = pokemon_folds, grid = en_grid,
                     metrics = metric_set(roc_auc))
write_rds(en_tune, "hw5_results/en_tune.rds")

# Random forest
rf_spec <- rand_forest(mtry = tune(), trees = tune(), min_n = tune()) %>%
  set_engine("ranger", importance = "impurity") %>%
  set_mode("classification")

rf_wflow <- workflow() %>% add_model(rf_spec) %>% add_recipe(pokemon_recipe)

rf_grid <- grid_regular(mtry(range = c(1, 8)),
                        trees(range = c(200, 1000)),
                        min_n(range = c(5, 40)),
                        levels = 8)

rf_tune <- tune_grid(rf_wflow, resamples = pokemon_folds, grid = rf_grid,
                     metrics = metric_set(roc_auc))
write_rds(rf_tune, "hw5_results/rf_tune.rds")

# ---------------------------------------------------------------- Abalone ----
set.seed(231)

abalone <- read_csv("data/abalone.csv") %>%
  mutate(age = rings + 1.5) %>%
  select(-rings)

abalone_split <- initial_split(abalone, prop = 0.75, strata = age)
abalone_train <- training(abalone_split)
abalone_folds <- vfold_cv(abalone_train, v = 5, strata = age)

abalone_recipe <- recipe(age ~ ., data = abalone_train) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_predictors())

ab_rf_spec <- rand_forest(mtry = tune(), trees = tune(), min_n = tune()) %>%
  set_engine("ranger") %>%
  set_mode("regression")

ab_rf_wflow <- workflow() %>% add_model(ab_rf_spec) %>% add_recipe(abalone_recipe)

ab_rf_grid <- grid_regular(mtry(range = c(1, 8)),
                           trees(range = c(100, 600)),
                           min_n(range = c(5, 40)),
                           levels = c(mtry = 8, trees = 3, min_n = 4))

ab_rf_tune <- tune_grid(ab_rf_wflow, resamples = abalone_folds, grid = ab_rf_grid,
                        metrics = metric_set(rmse, rsq))
write_rds(ab_rf_tune, "hw5_results/ab_rf_tune.rds")
