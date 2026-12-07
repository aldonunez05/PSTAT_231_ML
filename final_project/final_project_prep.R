# Final project: data cleaning and feature engineering.
# Sourced by both final_project_tuning.R and final_project.Rmd so the two
# always use exactly the same data.

library(tidyverse)

# Keyword flags for language that seems typical of scams. The list was fixed
# before looking at the fraud rates, so it does not use the test data.
scam_keywords <- c(
  kw_earn        = "\\bearn(ing|ings)?\\b",
  kw_cash        = "\\bcash\\b",
  kw_money       = "\\bmoney\\b",
  kw_home        = "work (from|at) home|home[- ]based",
  kw_data_entry  = "data entry",
  kw_no_exp      = "no experience",
  kw_weekly      = "\\bweekly\\b|per week",
  kw_immediately = "\\bimmediate(ly)?\\b|apply now|urgent"
)

word_count <- function(x) if_else(is.na(x), 0L, str_count(x, "\\S+"))

load_jobs <- function(path = "fake_job_postings.csv") {
  raw <- read_csv(path, na = c("", "NA"), show_col_types = FALSE) %>%
    # Drop exact re-posts (identical in every column except the ID) so the
    # same posting cannot end up in both the training and test sets
    distinct(across(-job_id), .keep_all = TRUE)

  all_text <- str_to_lower(paste(raw$title,
                                 coalesce(raw$description, ""),
                                 coalesce(raw$requirements, ""),
                                 coalesce(raw$benefits, "")))

  jobs <- raw %>%
    mutate(
      # Outcome: "Fake" is the first level, so tidymodels treats it as the event
      fraudulent = factor(if_else(fraudulent == 1, "Fake", "Real"),
                          levels = c("Fake", "Real")),

      # Binary metadata
      across(c(telecommuting, has_company_logo, has_questions), as.integer),

      # Presence indicators for fields that are often blank
      has_company_profile = as.integer(!is.na(company_profile)),
      has_requirements    = as.integer(!is.na(requirements)),
      has_benefits        = as.integer(!is.na(benefits)),
      has_salary          = as.integer(!is.na(salary_range)),
      has_department      = as.integer(!is.na(department)),

      # Lengths (words); 0 when the field is missing
      title_words       = word_count(title),
      profile_words     = word_count(company_profile),
      description_words = word_count(description),
      requirements_words = word_count(requirements),
      benefits_words    = word_count(benefits),

      # The dataset anonymizes links, emails and phone numbers with tokens
      n_urls   = str_count(coalesce(description, ""), "#URL_"),
      has_email = as.integer(str_detect(all_text, "#email_")),
      has_phone = as.integer(str_detect(all_text, "#phone_")),

      # Location: keep the country code
      country = coalesce(str_trim(str_extract(location, "^[^,]+")), "Unknown"),

      # Categorical fields: missing becomes its own level
      across(c(employment_type, required_experience, required_education,
               industry, `function`),
             ~ factor(coalesce(.x, "Not listed")))
    ) %>%
    rename(job_function = `function`)

  # Keyword flags
  for (k in names(scam_keywords)) {
    jobs[[k]] <- as.integer(str_detect(all_text, scam_keywords[[k]]))
  }

  jobs %>% mutate(country = factor(country))
}

# Columns used as predictors in the models
predictor_vars <- c(
  "telecommuting", "has_company_logo", "has_questions",
  "has_company_profile", "has_requirements", "has_benefits", "has_salary",
  "has_department",
  "title_words", "profile_words", "description_words", "requirements_words",
  "benefits_words", "n_urls", "has_email", "has_phone",
  names(scam_keywords),
  "employment_type", "required_experience", "required_education",
  "industry", "job_function", "country"
)
