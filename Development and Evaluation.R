##代码1
library(caret)
library(pbapply)
library(extraTrees)
library(rlang)
library(tidyverse)
library(reshape2)
library(openxlsx)
library(DALEX)
library(readr)
library(gbm)
library(dplyr)
library(caret)
library(ggplot2)
library(pROC)
library(rms)
library(rmda)
library(dcurves)
library(Hmisc)
library(ResourceSelection)
library(DynNom)
library(survey)
library(caret)
library(foreign)
library(plotROC)
library(survival)
library(shapper)
library(iml)
library(e1071)
library(ROCR)
library(corrplot)
library(lattice)
library(Formula)
library(SparseM)
library(survival)



library(riskRegression)
library(tableone)
library(pheatmap)
library(fastshap)
library(naivebayes)
library(ingredients)
library(mlr3)
library(table1)
library(tableone)
library(adabag)
library(RColorBrewer)
library(VIM)
library(mice)
library(autoReg)
library(cvms)
library(tibble)
library(plotROC)
library(pROC)
library(ggplot2)
library(cvms)
library(tibble)
library(corrplot)
library(data.table)
library(pheatmap)
library(ComplexHeatmap)
library(RColorBrewer)
library(circlize)
library(ROSE)
library(DMwR)
library(scales)
library(lightgbm)
library(plotROC)
library(pROC)
library(ggplot2)
library(kernelshap)  
library(shapviz)
library(caret)
library(rJava)
library(rms)


library(mlr3)
library(mlr3learners)
library(mlr3tuning)
library(mlr3mbo)
library(paradox)
library(mlr3verse)


# ===== 初始化环境 =====
library(mlr3)
library(mlr3learners)
library(mlr3tuning)
library(mlr3mbo)
library(paradox)
library(mlr3verse)
library(data.table)

# ===== 初始化环境 =====
library(mlr3)
library(mlr3learners)
library(mlr3tuning)
library(mlr3mbo)
library(paradox)
library(mlr3verse)
library(data.table)


# ===== 初始化环境 =====
library(mlr3)
library(mlr3learners)
library(mlr3tuning)
library(mlr3mbo)
library(paradox)
library(mlr3verse)
library(data.table)
library(paradox)




# ===== 加载数据 =====
setwd("C:/Users/YZC/Desktop/HCCER/SY")
train_data <- read.csv("train.csv", header = TRUE, encoding = "GBK")
test_data <- read.csv("test.csv", header = TRUE, encoding = "GBK")
train_data$ER <- factor(train_data$ER, levels = c(0, 1), labels = c("No", "Yes"))
test_data$ER <- factor(test_data$ER, levels = c(0, 1), labels = c("No", "Yes"))
# ===== 提取变量 =====
var <- c("ER","multiple","size5","MVI" , "satellite" ,"margin1cm", "capsule","CA199positive" ,"bloodloss","BCLCstage","AFP400","transfusion","differentiation",
         "PLOS" ,"ALB35"          )
train_data <- train_data[, var]
test_data <- test_data[, var]
# ===== 定义任务 =====
task = TaskClassif$new(id = "HCC", backend = train_data, target = "ER", positive = "Yes")

# ===== 定义候选 Learners（不包含 LightGBM） =====
learners = list(
  RandomForest = lrn("classif.ranger", predict_type = "prob"),
  XGBoost      = lrn("classif.xgboost", predict_type = "prob"),
  SVM          = lrn("classif.svm", predict_type = "prob"),
  NeuralNet    = lrn("classif.nnet", predict_type = "prob"),
  KNN          = lrn("classif.kknn", predict_type = "prob"),
  NaiveBayes   = lrn("classif.naive_bayes", predict_type = "prob"),
  DecisionTree = lrn("classif.rpart", predict_type = "prob")
)

# ===== 定义贝叶斯优化函数 =====
bayes_optimize <- function(learner, search_space, task, max_evals = 30) {
  instance = TuningInstanceSingleCrit$new(
    task = task,
    learner = learner,
    resampling = rsmp("cv", folds = 5),
    measure = msr("classif.auc"),
    search_space = search_space,
    terminator = trm("evals", n_evals = max_evals)
  )
  tuner = tnr("mbo")
  tuner$optimize(instance)
  learner$param_set$values = instance$result_learner_param_vals
  learner$train(task)
  return(learner)
}

# ===== 设置各模型参数空间并训练模型 =====
trained_models <- list()



# XGBoost
xgb_space = ps(
  nrounds = p_int(50, 200),
  max_depth = p_int(2, 8),
  eta = p_dbl(0.01, 0.3),
  subsample = p_dbl(0.5, 1.0),
  colsample_bytree = p_dbl(0.5, 1.0),
  min_child_weight = p_dbl(1, 10)
)


trained_models$XGBoost <- bayes_optimize(learners$XGBoost, xgb_space, task)

# Random Forest
rf_space = ps(
  num.trees = p_int(100, 500),
  min.node.size = p_int(1, 10),
  sample.fraction = p_dbl(0.5, 1.0)
)

trained_models$RandomForest <- bayes_optimize(learners$RandomForest, rf_space, task)


# SVM
svm_space = ps(
  type = p_fct(levels = "C-classification"),
  kernel = p_fct(levels = "radial"),
  cost = p_dbl(0.01, 10),
  gamma = p_dbl(0.001, 1)
)

trained_models$SVM <- bayes_optimize(learners$SVM, svm_space, task)


# KNN
knn_space = ps(
  k = p_int(3, 30)
)
trained_models$KNN <- bayes_optimize(learners$KNN, knn_space, task)

# Naive Bayes（参数少）
trained_models$NaiveBayes <- learners$NaiveBayes
trained_models$NaiveBayes$train(task)

# ===== 定义决策树参数空间并贝叶斯优化 =====
dt_space = ps(
  cp = p_dbl(0.0001, 0.1),          # 复杂度参数（越小越复杂）
  minsplit = p_int(2, 20),          # 分裂所需最小样本数
  maxdepth = p_int(1, 10)           # 最大深度
)

trained_models$DecisionTree <- bayes_optimize(learners$DecisionTree, dt_space, task)

# 输出模型对象列表
trained_models







# ===== 代码2（完整版）：测试/训练集 ROC（使用 geom_roc）与 DCA 曲线 =====
library(pROC)
library(plotROC)
library(rmda)
library(ggplot2)
library(dplyr)
library(tidyr)
library(caret)

# 模型顺序与配色映射
model_order  <- c("XGBoost","RandomForest","SVM","KNN","NaiveBayes","DecisionTree")
model_colors <- c(
  XGBoost      = "#DE9B13",
  RandomForest = "#57ABDB",
  SVM          = "#C2749F",
  KNN          = "#E7DC49",
  NaiveBayes   = "#CB5D17",
  DecisionTree = "#10976F"
)

# —— 准备测试集数据 & 预测概率 —— 
test_task <- TaskClassif$new(id="HCC_test", backend=test_data, target="ER", positive="Yes")
newdata   <- test_data
for(m in model_order){
  newdata[[m]] <- trained_models[[m]]$predict(test_task)$prob[,"Yes"]
}

# —— 构建绘图所需的 long 格式 ROC 数据 & 计算 AUC 标签 —— 
roc_df_test <- newdata %>%
  select(ER, all_of(model_order)) %>%
  pivot_longer(-ER, names_to="Model", values_to="score") %>%
  mutate(label = ifelse(ER=="Yes",1,0),
         Model = factor(Model, levels=model_order))

ROC_label_test <- sapply(model_order, function(m){
  roc_obj <- roc(newdata$ER, newdata[[m]])
  auc_v   <- round(auc(roc_obj),3)
  ci_auc  <- ci.auc(roc_obj)
  sprintf("%s (AUC=%.3f,95%%CI:%.3f-%.3f)", m, auc_v, ci_auc[1], ci_auc[3])
})
names(ROC_label_test) <- model_order

# —— 绘制测试集 ROC 曲线 —— 
p_test_roc <- ggplot(roc_df_test, aes(d=label, m=score, color=Model)) +
  geom_roc(n.cuts=0, size=1.5) +
  geom_abline(slope=1, intercept=0, linetype="dashed", color="grey50") +
  scale_color_manual(values=model_colors, breaks=model_order, labels=ROC_label_test) +
  labs(title="测试集 ROC 曲线", x="False Positive Rate", y="True Positive Rate") +
  theme_bw(base_size=14) +
  theme(
    plot.title       = element_text(hjust=0.5, face="bold"),
    axis.title       = element_text(face="bold"),
    axis.text        = element_text(face="bold"),
    legend.title     = element_blank(),
    legend.text      = element_text(size=10),
    legend.position  = c(0.7,0.25),
    legend.background= element_blank(),
    panel.border     = element_rect(color="black", size=1)
  )

pdf("Test_ROC.pdf", width=7, height=7)
print(p_test_roc)
dev.off()

# —— 测试集 DCA 曲线 —— 
dca_data_test <- newdata
dca_data_test$ER <- ifelse(dca_data_test$ER=="Yes",1,0)
DCA_list_test <- lapply(model_order, function(m){
  decision_curve(as.formula(paste("ER ~", m)),
                 data=dca_data_test,
                 study.design="cohort",
                 bootstraps=50)
})
names(DCA_list_test) <- model_order

pdf("Test_DCA.pdf", width=7, height=7)
plot_decision_curve(DCA_list_test, curve.names=model_order, lwd=2,
                    confidence.intervals="none",
                    cost.benefit.axis=FALSE,
                    legend.position="topright") +
  theme(
    plot.title    = element_text(hjust=0.5, face="bold"),
    axis.text     = element_text(face="bold"),
    legend.title  = element_blank(),
    legend.text   = element_text(size=10, face="bold"),
    panel.border  = element_rect(color="black", size=1)
  )
dev.off()

# —— 准备训练集数据 & 预测概率 —— 
train_task <- TaskClassif$new(id="HCC_train", backend=train_data, target="ER", positive="Yes")
traindata  <- train_data
for(m in model_order){
  traindata[[m]] <- trained_models[[m]]$predict(train_task)$prob[,"Yes"]
}

# —— 构建训练集 ROC 数据 & 计算 AUC 标签 —— 
roc_df_train <- traindata %>%
  select(ER, all_of(model_order)) %>%
  pivot_longer(-ER, names_to="Model", values_to="score") %>%
  mutate(label=ifelse(ER=="Yes",1,0),
         Model=factor(Model,levels=model_order))

ROC_label_train <- sapply(model_order, function(m){
  roc_obj <- roc(traindata$ER, traindata[[m]])
  auc_v   <- round(auc(roc_obj),3)
  ci_auc  <- ci.auc(roc_obj)
  sprintf("%s (AUC=%.3f,95%%CI:%.3f-%.3f)", m, auc_v, ci_auc[1], ci_auc[3])
})
names(ROC_label_train) <- model_order

# —— 绘制训练集 ROC 曲线 —— 
p_train_roc <- ggplot(roc_df_train, aes(d=label,m=score,color=Model)) +
  geom_roc(n.cuts=0, size=1.5) +
  geom_abline(slope=1, intercept=0, linetype="dashed", color="grey50") +
  scale_color_manual(values=model_colors, breaks=model_order, labels=ROC_label_train) +
  labs(title="训练集 ROC 曲线", x="False Positive Rate", y="True Positive Rate") +
  theme_bw(base_size=14) +
  theme(
    plot.title       = element_text(hjust=0.5, face="bold"),
    axis.title       = element_text(face="bold"),
    axis.text        = element_text(face="bold"),
    legend.title     = element_blank(),
    legend.text      = element_text(size=10),
    legend.position  = c(0.7,0.25),
    legend.background= element_blank(),
    panel.border     = element_rect(color="black", size=1)
  )

pdf("Train_ROC.pdf", width=7, height=7)
print(p_train_roc)
dev.off()

# —— 训练集 DCA 曲线 —— 
dca_data_train <- traindata
dca_data_train$ER <- ifelse(dca_data_train$ER=="Yes",1,0)
DCA_list_train <- lapply(model_order, function(m){
  decision_curve(as.formula(paste("ER ~", m)),
                 data=dca_data_train,
                 study.design="cohort",
                 bootstraps=50)
})
names(DCA_list_train) <- model_order

pdf("Train_DCA.pdf", width=7, height=7)
plot_decision_curve(DCA_list_train, curve.names=model_order, lwd=2,
                    confidence.intervals="none",
                    cost.benefit.axis=FALSE,
                    legend.position="topright") +
  theme(
    plot.title    = element_text(hjust=0.5, face="bold"),
    axis.text     = element_text(face="bold"),
    legend.title  = element_blank(),
    legend.text   = element_text(size=10, face="bold"),
    panel.border  = element_rect(color="black", size=1)
  )
dev.off()







# ===== 代码3（最终版）：按指定顺序输出训练/测试集性能指标并附带配色 =====

# 加载必要包
library(pROC)
library(caret)
library(dplyr)

# 模型顺序与配色映射
model_order  <- c("XGBoost","RandomForest","SVM","KNN","NaiveBayes","DecisionTree")
model_colors <- c(
  XGBoost      = "#DE9B13",
  RandomForest = "#57ABDB",
  SVM          = "#C2749F",
  KNN          = "#E7DC49",
  NaiveBayes   = "#CB5D17",
  DecisionTree = "#10976F"
)
# ===== 共用函数：计算性能指标（精简版） =====
compute_metrics <- function(data, true_label, pred_prob, positive_class = "Yes") {
  # 计算 ROC 并确定最佳阈值（Youden 指数最大）
  roc_obj <- roc(response = data[[true_label]], predictor = data[[pred_prob]])
  bestp   <- roc_obj$thresholds[which.max(roc_obj$sensitivities + roc_obj$specificities - 1)]
  
  # 根据最佳阈值二分类
  pred_class <- factor(ifelse(data[[pred_prob]] > bestp, positive_class, "No"),
                       levels = c("No", "Yes"))
  ref_class  <- factor(data[[true_label]], levels = c("No", "Yes"))
  
  # 混淆矩阵及指标
  cm <- confusionMatrix(pred_class, ref_class, positive = "Yes", mode = "everything")
  
  # Brier Score
  brier <- mean((ifelse(ref_class == "Yes", 1, 0) - data[[pred_prob]])^2, na.rm = TRUE)
  
  # 返回单模型指标
  data.frame(
    Model       = pred_prob,
    Threshold   = bestp,
    Accuracy    = cm$overall["Accuracy"],
    Sensitivity = cm$byClass["Sensitivity"],
    Specificity = cm$byClass["Specificity"],
    Precision   = cm$byClass["Precision"],
    F1          = cm$byClass["F1"],
    Brier       = round(brier, 4),
    stringsAsFactors = FALSE
  )
}

# ===== 测试集指标输出 =====
test_metrics <- bind_rows(
  lapply(model_order, function(m) compute_metrics(newdata, "ER", m))
) %>%
  # 按指定顺序排列，并附带配色列
  mutate(
    Model = factor(Model, levels = model_order),
    Color = model_colors[as.character(Model)]
  ) %>%
  arrange(Model)

write.csv(test_metrics, "Test_Evaluation_full.csv", row.names = FALSE)

# ===== 训练集指标输出 =====
train_metrics <- bind_rows(
  lapply(model_order, function(m) compute_metrics(traindata, "ER", m))
) %>%
  mutate(
    Model = factor(Model, levels = model_order),
    Color = model_colors[as.character(Model)]
  ) %>%
  arrange(Model)

write.csv(train_metrics, "Train_Evaluation_full.csv", row.names = FALSE)







# ===== 代码4（更新版）：多模型五指标折线图，按指定顺序与配色 =====
library(ggplot2)
library(readr)
library(dplyr)
library(tidyr)

# 模型顺序与配色映射（与前面统一）
model_order  <- c("XGBoost","RandomForest","SVM","KNN","NaiveBayes","DecisionTree")
model_colors <- c(
  XGBoost      = "#DE9B13",
  RandomForest = "#57ABDB",
  SVM          = "#C2749F",
  KNN          = "#E7DC49",
  NaiveBayes   = "#CB5D17",
  DecisionTree = "#10976F"
)

# ===== 读取性能指标表格 =====
train_metrics <- read_csv("Train_Evaluation_full.csv") %>%
  mutate(Model = factor(Model, levels = model_order))
test_metrics  <- read_csv("Test_Evaluation_full.csv") %>%
  mutate(Model = factor(Model, levels = model_order))

# ===== 指定指标顺序 =====
metric_order <- c("Accuracy", "Sensitivity", "Specificity", "Precision", "F1")

# ===== 长格式数据整理函数 =====
to_long <- function(df) {
  df %>%
    select(Model, all_of(metric_order)) %>%
    pivot_longer(cols = metric_order, names_to = "Metric", values_to = "Value") %>%
    mutate(Metric = factor(Metric, levels = metric_order))
}

train_long <- to_long(train_metrics)
test_long  <- to_long(test_metrics)

# ===== 绘图函数 =====
plot_performance <- function(data, title) {
  ggplot(data, aes(x = Metric, y = Value, group = Model, color = Model)) +
    geom_point(size = 3) +
    geom_line(size = 1.2) +
    scale_color_manual(values = model_colors, breaks = model_order) +
    scale_y_continuous(breaks = seq(0, 1, 0.2), limits = c(0, 1)) +
    labs(title = title, x = "评估指标", y = "指标数值") +
    theme_minimal(base_size = 14) +
    theme(
      axis.text.x         = element_text(angle = 45, hjust = 1),
      axis.title.x        = element_text(size = 14, face = "bold"),
      axis.title.y        = element_text(size = 14, face = "bold"),
      legend.title        = element_blank(),
      legend.text         = element_text(size = 12),
      legend.position     = c(0.8, 0.2),
      panel.border        = element_rect(color = "black", fill = NA, linewidth = 1),
      axis.line           = element_line(color = "black", linewidth = 0.6)
    )
}

# ===== 绘图并导出 =====
p1 <- plot_performance(train_long, "训练集模型性能指标对比")
p2 <- plot_performance(test_long,  "测试集模型性能指标对比")

# 导出 PDF
pdf("Train_Model_Performance_LinePlot.pdf", width = 8, height = 6)
print(p1)
dev.off()

pdf("Test_Model_Performance_LinePlot.pdf", width = 8, height = 6)
print(p2)
dev.off()



















# ===== 代码5（更新版，按指定顺序与配色绘制 Loess 平滑后的 PR 曲线） =====
library(PRROC)
library(ggplot2)
library(dplyr)

# 模型顺序与配色映射
model_order  <- c("XGBoost","RandomForest","SVM","KNN","NaiveBayes","DecisionTree")
model_colors <- c(
  XGBoost      = "#DE9B13",
  RandomForest = "#57ABDB",
  SVM          = "#C2749F",
  KNN          = "#E7DC49",
  NaiveBayes   = "#CB5D17",
  DecisionTree = "#10976F"
)
# ===== 函数：绘制平滑后的 PR 曲线 (Loess) 并显示 AUPRC+95%CI =====
plot_pr_curve_loess <- function(data, label_col, model_names, title) {
  pr_list      <- list()
  metrics_list <- list()
  lbl          <- ifelse(data[[label_col]] == "Yes", 1, 0)
  
  # 1. 收集各模型原始 PR 点 & 计算 AUPRC+CI
  for (mod in model_names) {
    scr <- data[[mod]]
    if (is.null(scr) || all(is.na(scr))) next
    if (length(unique(scr)) <= 1)   next
    if (sum(lbl==1) < 2 || sum(lbl==0) < 2) next
    
    pr_out <- tryCatch({
      pr.curve(
        scores.class0 = scr[lbl==1],
        scores.class1 = scr[lbl==0],
        curve = TRUE
      )
    }, error = function(e) NULL)
    if (is.null(pr_out) || nrow(pr_out$curve) == 0) next
    
    # 保存原始点
    pr_list[[mod]] <- data.frame(
      Recall    = pr_out$curve[,1],
      Precision = pr_out$curve[,2],
      Model     = mod,
      stringsAsFactors = FALSE
    )
    
    # Bootstrap 估计 AUPRC CI
    set.seed(2025)
    boot_auc <- replicate(200, {
      idx <- sample.int(length(lbl), replace = TRUE)
      lb  <- lbl[idx]; sc <- scr[idx]
      if (sum(lb==1) < 2 || sum(lb==0) < 2) return(NA)
      prb <- pr.curve(
        scores.class0 = sc[lb==1],
        scores.class1 = sc[lb==0],
        curve = FALSE
      )
      prb$auc.integral
    })
    boot_auc <- na.omit(boot_auc)
    if (length(boot_auc) < 5) next
    
    metrics_list[[mod]] <- data.frame(
      Model   = mod,
      AUPRC   = pr_out$auc.integral,
      CI_low  = quantile(boot_auc, 0.025),
      CI_high = quantile(boot_auc, 0.975),
      stringsAsFactors = FALSE
    )
  }
  
  pr_data    <- bind_rows(pr_list)
  metrics_df <- bind_rows(metrics_list)
  if (nrow(pr_data) == 0 || nrow(metrics_df) == 0) {
    stop("无有效模型可绘制 PR 曲线，请检查数据和 model_names。")
  }
  
  # 构建图例标签
  metrics_df <- metrics_df %>%
    mutate(Label = paste0(
      Model,
      " (AUPRC=", sprintf("%.3f", AUPRC),
      ", 95%CI:", sprintf("%.3f", CI_low), "-", sprintf("%.3f", CI_high), ")"
    ))
  
  # 合并标签
  pr_data <- pr_data %>%
    inner_join(metrics_df[, c("Model","Label")], by = "Model")
  
  # 2. Loess 平滑
  smooth_list <- list()
  for (mod in model_order) {
    sub <- pr_data %>% filter(Model == mod)
    if (nrow(sub) < 5) next
    lo <- loess(Precision ~ Recall, data = sub, span = 0.2)
    r_seq <- seq(0, 1, length.out = 200)
    p_pred <- predict(lo, newdata = data.frame(Recall = r_seq))
    smooth_list[[mod]] <- data.frame(
      Recall    = r_seq,
      Precision = p_pred,
      Model     = mod,
      Label     = unique(sub$Label),
      stringsAsFactors = FALSE
    )
  }
  smoothed <- bind_rows(smooth_list)
  if (nrow(smoothed) == 0) {
    stop("Loess 平滑后无有效点，请降低 span 或检查原始曲线。")
  }
  
  # 3. 绘图
  ggplot(smoothed, aes(x = Recall, y = Precision, color = Model, group = Label)) +
    geom_line(size = 0.8) +
    labs(title = title, x = "Recall", y = "Precision") +
    coord_fixed() +
    scale_color_manual(
      values = model_colors,
      breaks = model_order,
      labels = metrics_df$Label[match(model_order, metrics_df$Model)]
    ) +
    theme_minimal(base_size = 14) +
    theme(
      legend.title         = element_blank(),
      legend.text          = element_text(size = 9),
      legend.position      = c(0.05, 0.05),
      legend.justification = c("left", "bottom"),
      legend.background    = element_rect(fill = alpha("white", 0.7), color = "black"),
      axis.title.x         = element_text(size = 14, face = "bold"),
      axis.title.y         = element_text(size = 14, face = "bold"),
      panel.border         = element_rect(color = "black", fill = NA, linewidth = 1),
      axis.line            = element_line(color = "black", linewidth = 0.6)
    ) +
    scale_x_continuous(limits = c(0,1), breaks = seq(0,1,0.2)) +
    scale_y_continuous(limits = c(0,1), breaks = seq(0,1,0.2))
}

# ===== 导出训练集 PR 曲线 =====
pdf("Train_Model_PR_Curves.pdf", width = 7, height = 7)
print(plot_pr_curve_loess(traindata, "ER", model_order, "训练集 PR 曲线（Loess 平滑）"))
dev.off()

# ===== 导出测试集 PR 曲线 =====
pdf("Test_Model_PR_Curves.pdf", width = 7, height = 7)
print(plot_pr_curve_loess(newdata, "ER", model_order, "测试集 PR 曲线（Loess 平滑）"))
dev.off()












# ===== 代码6（更新版）：按指定顺序与配色绘制校准曲线 & Brier ±95%CI =====
library(ggplot2)
library(dplyr)

# 模型顺序与配色映射
model_order  <- c("XGBoost","RandomForest","SVM","KNN","NaiveBayes","DecisionTree")
model_colors <- c(
  XGBoost      = "#DE9B13",
  RandomForest = "#57ABDB",
  SVM          = "#C2749F",
  KNN          = "#E7DC49",
  NaiveBayes   = "#CB5D17",
  DecisionTree = "#10976F"
)

# ===== 函数：绘制校准曲线 & 计算 Brier Score + 95% CI =====
plot_calibration_brier <- function(data, label_col, model_names, title, n_bins = 10, n_boot = 200) {
  calib_list   <- list()
  metrics_list <- list()
  y_true       <- ifelse(data[[label_col]] == "Yes", 1, 0)
  
  for (mod in model_names) {
    if (!(mod %in% names(data))) next
    pred <- data[[mod]]
    if (all(is.na(pred)) || length(unique(pred)) <= 1) next
    
    # 计算 Brier Score 与 CI
    brier      <- mean((pred - y_true)^2, na.rm = TRUE)
    set.seed(2025)
    boot_brier <- replicate(n_boot, {
      idx <- sample.int(length(y_true), replace = TRUE)
      yb  <- y_true[idx]; pb <- pred[idx]
      if (length(unique(yb)) < 2) return(NA)
      mean((pb - yb)^2, na.rm = TRUE)
    })
    boot_brier <- na.omit(boot_brier)
    ci_low     <- quantile(boot_brier, 0.025)
    ci_high    <- quantile(boot_brier, 0.975)
    
    metrics_list[[mod]] <- data.frame(
      Model = mod,
      Label = paste0(
        mod,
        " (Brier=", sprintf("%.3f", brier),
        ", 95%CI:", sprintf("%.3f", ci_low), "-", sprintf("%.3f", ci_high), ")"
      ),
      stringsAsFactors = FALSE
    )
    
    # 构造分箱校准点
    df <- data.frame(pred = pred, obs = y_true) %>%
      filter(!is.na(pred)) %>%
      mutate(bin = cut(pred,
                       breaks = unique(quantile(pred, probs = seq(0, 1, length.out = n_bins + 1), na.rm = TRUE)),
                       include.lowest = TRUE)) %>%
      group_by(bin) %>%
      summarise(
        mean_pred = mean(pred, na.rm = TRUE),
        obs_rate  = mean(obs, na.rm = TRUE),
        .groups = "drop"
      ) %>%
      mutate(Model = mod)
    
    calib_list[[mod]] <- df
  }
  
  calib_df   <- bind_rows(calib_list)
  metrics_df <- bind_rows(metrics_list)
  if (nrow(calib_df) == 0) stop("没有有效模型可绘制校准曲线。")
  
  calib_df <- calib_df %>%
    left_join(metrics_df, by = "Model")
  
  # 绘图
  ggplot(calib_df, aes(x = mean_pred, y = obs_rate, color = Model, group = Label)) +
    geom_line(size = 1) +
    geom_point(size = 2) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +
    labs(title = title,
         x = "Mean Predicted Probability",
         y = "Observed Event Rate") +
    coord_equal() +
    scale_color_manual(
      values = model_colors,
      breaks = model_order,
      labels = metrics_df$Label[match(model_order, metrics_df$Model)]
    ) +
    theme_minimal(base_size = 14) +
    theme(
      legend.title         = element_blank(),
      legend.text          = element_text(size = 9),
      legend.position      = c(0.95, 0.05),
      legend.justification = c("right", "bottom"),
      legend.background    = element_rect(fill = alpha("white", 0.7), color = "black"),
      axis.title.x         = element_text(size = 14, face = "bold"),
      axis.title.y         = element_text(size = 14, face = "bold"),
      panel.border         = element_rect(color = "black", fill = NA, linewidth = 1),
      axis.line            = element_line(color = "black", linewidth = 0.6)
    ) +
    scale_x_continuous(limits = c(0,1), breaks = seq(0,1,0.2)) +
    scale_y_continuous(limits = c(0,1), breaks = seq(0,1,0.2))
}

# ===== 导出训练集校准曲线 =====
pdf("Train_Calibration_Curve.pdf", width = 8, height = 8)
print(plot_calibration_brier(traindata, "ER", model_order, "训练集 校准曲线 (Brier ± 95%CI)"))
dev.off()

# ===== 导出测试集校准曲线 =====
pdf("Test_Calibration_Curve.pdf", width = 8, height = 8)
print(plot_calibration_brier(newdata, "ER", model_order, "测试集 校准曲线 (Brier ± 95%CI)"))
dev.off()












# ===== 简化版：统一 SHAP 计算与绘图流程（适用于所有模型） =====

library(fastshap)
library(reshape2)
library(dplyr)
library(tidyr)
library(ggplot2)
library(ggbeeswarm)
library(viridis)
library(data.table)

# 特征数据准备
X_data <- train_data[, setdiff(names(train_data), "ER")]

# 目标模型与预测函数映射（含6个模型）
model_list <- list(
  RandomForest = trained_models$RandomForest,
  XGBoost      = trained_models$XGBoost,
  SVM          = trained_models$SVM,
  KNN          = trained_models$KNN,
  NaiveBayes   = trained_models$NaiveBayes,
  DecisionTree = trained_models$DecisionTree
)

predict_fun_list <- lapply(model_list, function(model) {
  function(model, newdata) {
    pred <- model$predict_newdata(as.data.table(newdata))
    as.numeric(pred$prob[, "Yes"])
  }
})

# 遍历模型，统一计算 SHAP 并绘图
for (model_name in names(model_list)) {
  model <- model_list[[model_name]]
  pred_fun <- predict_fun_list[[model_name]]
  
  set.seed(123)
  shap_values <- fastshap::explain(
    object = model,
    feature_names = colnames(X_data),
    newdata = X_data,
    X = X_data,
    pred_wrapper = pred_fun,
    nsim = 100
  )
  
  shap_long <- melt(shap_values)
  colnames(shap_long) <- c("Sample", "Feature", "SHAP")
  
  X_long <- X_data %>%
    mutate(Sample = 1:nrow(.)) %>%
    pivot_longer(cols = -Sample, names_to = "Feature", values_to = "Feature_value")
  
  shap_long <- shap_long %>%
    left_join(X_long, by = c("Sample", "Feature"))
  
  feature_order <- shap_long %>%
    group_by(Feature) %>%
    summarise(mean_abs_shap = mean(abs(SHAP)), .groups = "drop") %>%
    arrange(desc(mean_abs_shap))
  
  shap_long$Feature <- factor(shap_long$Feature, levels = rev(feature_order$Feature))
  
  # ===== SHAP Beeswarm 图 =====
  p_beeswarm <- ggplot(shap_long, aes(x = SHAP, y = Feature, color = Feature_value)) +
    geom_quasirandom(groupOnX = FALSE, alpha = 0.7, size = 1.2) +
    scale_color_viridis_c(option = "D", direction = -1, limits = c(0, 3)) +
    theme_minimal(base_size = 14) +
    labs(
      title = paste("SHAP Beeswarm Plot (", model_name, ")"),
      x = "SHAP value",
      color = "Feature value"
    )
  print(p_beeswarm)
  
  # ===== SHAP变量重要性图 =====
  feature_order$Feature <- factor(feature_order$Feature, levels = rev(feature_order$Feature))
  
  p_varimp <- ggplot(feature_order, aes(x = mean_abs_shap, y = Feature, fill = mean_abs_shap)) +
    geom_col(width = 0.7) +
    scale_fill_viridis_c(option = "D", direction = -1) +
    theme_minimal(base_size = 14) +
    labs(
      title = paste("SHAP Feature Importance (", model_name, ")"),
      x = "Mean(|SHAP value|)"
    )
  print(p_varimp)
}


























# =============================================================
# 0. 载入核心包
# =============================================================
library(data.table)
library(DALEX)
library(shapviz)
library(ggplot2)
library(viridis)

# =============================================================
# 1. 自定义颜色与数据准备
# =============================================================
# 统一配色：Viridis 紫（正）+黄（负）
pos_col <- viridis(5, option = "D", direction = -1)[1]  # 紫色
neg_col <- viridis(5, option = "D", direction = -1)[5]  # 黄色

# 训练数据
X_df  <- as.data.frame(X_data)                     # 特征
y_num <- ifelse(train_data$ER == "Yes", 1, 0)      # 目标变量

# 模型列表
model_list <- list(
  RandomForest = trained_models$RandomForest,
  XGBoost      = trained_models$XGBoost,
  SVM          = trained_models$SVM,
  KNN          = trained_models$KNN,
  NaiveBayes   = trained_models$NaiveBayes,
  DecisionTree = trained_models$DecisionTree
)

# 统一预测函数（返回 "Yes" 概率）
predict_fun_list <- lapply(model_list, function(mod) {
  function(m, newdata) {
    pr <- m$predict_newdata(as.data.table(newdata))
    as.numeric(pr$prob[, "Yes"])
  }
})

# =============================================================
# 2. 循环绘制 Force Plot
# =============================================================
set.seed(2025)  # 可复现

for (model_name in names(model_list)) {
  message(">>> 生成  ", model_name, "  的 Force Plot ...")
  
  mod      <- model_list[[model_name]]
  pred_fun <- predict_fun_list[[model_name]]
  
  # 随机抽取一个样本
  case_id <- sample(seq_len(nrow(X_df)), 1)
  new_obs <- X_df[case_id, , drop = FALSE]
  
  # 构建 explainer
  explainer <- DALEX::explain(
    model            = mod,
    data             = X_df,
    y                = y_num,
    predict_function = pred_fun,
    label            = model_name,
    verbose          = FALSE
  )
  
  # 计算 SHAP 值
  pp <- DALEX::predict_parts(
    explainer       = explainer,
    new_observation = new_obs,
    type            = "shap",
    B               = 50,
    X               = X_df  # 关键：传入背景数据
  )
  
  # shapviz Force Plot（精细美化）
  sv <- shapviz(pp)
  p  <- sv_force(
    sv,
    bar_height = 0.35,
    pos_color  = pos_col,
    neg_color  = neg_col
  ) +
    ggtitle(sprintf("Force Plot — %s (case %d)", model_name, case_id)) +
    theme_minimal(base_size = 14)
  
  print(p)
  
  # 可选：保存为 PNG 图
  # ggsave(sprintf("%s_force_case%d.png", model_name, case_id),
  #        plot = p, width = 8, height = 4, dpi = 300)
}





