root <- Sys.getenv("TFS_ROOT")
stopifnot(nzchar(root))
setwd(file.path(root,"covariates"))
# Load the package
library(readxl)
library(dplyr)
library(tidyr)
# Read a specific sheet
df <- read_excel("PANAS.xlsx", sheet = "PANAS")
df[df == '-'] <- NA
df <- df[, !(names(df) %in% c("t_notes", "b_notes", "c_notes"))]
# ----
df_clean <- df[rowSums(!is.na(df[ , -1])) > 0, ]
df_clean <- df_clean[, colSums(!is.na(df_clean)) > 0]
df_clean <- df_clean[complete.cases(df_clean[, -1]), ]
df_clean <- df_clean %>% select(-starts_with("t"))
# ----
df_clean[, -1] <- lapply(df_clean[, -1], function(x) as.numeric(as.character(x)))
# Positive: 1, 5, 9, 11, 12, 14, 15, 16, 17, 19, 20, 22, 23
# Negative: 2, 3, 4, 6,  7,  8, 10, 13, 18, 21, 24, 25, 26, 27
positive_b_idx = c(1, 5, 9, 11, 12, 14, 15, 16, 17, 19, 20, 22, 23, 24)+1
negative_b_idx = c(2, 3, 4, 6,  7,  8, 10, 13, 18, 21, 25, 26, 27)+1
positive_c_idx = positive_b_idx + 27
negative_c_idx = negative_b_idx + 27

df_clean$positive_b_sum <- rowSums(df_clean[, positive_b_idx], na.rm = TRUE)
df_clean$negative_b_sum <- rowSums(df_clean[, negative_b_idx], na.rm = TRUE)
df_clean$positive_c_sum <- rowSums(df_clean[, positive_c_idx], na.rm = TRUE)
df_clean$negative_c_sum <- rowSums(df_clean[, negative_c_idx], na.rm = TRUE)
# ----
cor.test(df_clean$positive_b_sum,df_clean$positive_c_sum,method = 'pearson')
cor.test(df_clean$negative_b_sum,df_clean$negative_c_sum,method = 'pearson')

t.test(df_clean$positive_b_sum,df_clean$positive_c_sum,pair=TRUE)
t.test(df_clean$negative_b_sum,df_clean$negative_c_sum,pair=TRUE)
# ----
df_clean$positive_change <- abs(df_clean[["positive_c_sum"]]/14 - df_clean[["positive_b_sum"]]/14)
df_clean$negative_change <- abs(df_clean[["negative_c_sum"]]/13 - df_clean[["negative_b_sum"]]/13)
df_clean$emotion_change <- abs((df_clean[["positive_c_sum"]]/14-df_clean[["negative_c_sum"]]/13)-(df_clean[["positive_b_sum"]]/14-df_clean[["negative_b_sum"]]/13))


write.csv(df_clean, "PANAS.csv", row.names = FALSE)
