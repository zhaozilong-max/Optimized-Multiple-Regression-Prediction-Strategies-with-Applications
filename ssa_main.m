clear; close all; clc;
%% 维度修正版SSA-LSTM参数优化框架（传统SSA版本）
tic
%% 数据预处理增强模块
% 数据路径配置
input_path = '1first_input.xlsx';
output_path = '1first_output.xlsx';

% 动态数据划分
geshu = 640;  
[shuru, shuchu] = data_loader(input_path, output_path);
[trainIdx, testIdx] = data_partition(size(shuru,1), geshu);

% 改进的标准化处理（维度修正）
[input_train, input_test, input_ps] = normalized_data(shuru, trainIdx, testIdx);
[output_train, output_test, output_ps] = normalized_data(shuchu, trainIdx, testIdx);

% +++ 关键维度调整 +++
input_train = reshape(input_train, [size(input_train,1), size(input_train,2)]); 
input_test = reshape(input_test, [size(input_test,1), size(input_test,2)]);

% 调整 output_train 和 output_test 的维度
output_train = output_train';
output_test = output_test';

% 将输入数据转换为元胞数组
input_train = num2cell(input_train, 1);
input_test = num2cell(input_test, 1);

%% 传统SSA参数优化核心模块
% 超参数配置
opt_params = struct(...
    'pop_size', 20, ...     
    'max_iter', 200, ...    % 迭代次数减少以保证运行时间
    'dim', 3, ...           
    'lb', [10, 0.001, 30],...
    'ub', [200, 0.05, 100],...
    'p_percent', 0.2 ...
);

% 运行传统SSA优化
[best_params, convergence] = traditional_SSA(opt_params, input_train, output_train);

%% LSTM模型构建与验证模块
% 参数解包
hidden_units = round(best_params(1));
learn_rate = best_params(2);
max_epochs = round(best_params(3));

% 动态网络架构
layers = [...
    sequenceInputLayer(size(input_train{1}, 1)) 
    lstmLayer(hidden_units, 'OutputMode', 'last')
    fullyConnectedLayer(1)
    regressionLayer()];

% 训练配置
options = trainingOptions('adam',...
    'MaxEpochs', max_epochs,...
    'LearnRateSchedule','piecewise',...
    'LearnRateDropPeriod', floor(max_epochs/2),...
    'LearnRateDropFactor',0.5,...
    'ValidationData', {input_test, output_test},...
    'ValidationFrequency', 30,...
    'Plots','training-progress',...
    'Verbose',0);

% 模型训练与验证
[net, trainInfo] = trainNetwork(input_train, output_train, layers, options);

%% 结果可视化与评估模块
% 训练集预测
trainPred = predict(net, input_train);
trainPred = mapminmax('reverse', trainPred, output_ps);

% 测试集预测
testPred = predict(net, input_test);
testPred = mapminmax('reverse', testPred, output_ps);

% 维度还原
output_train = mapminmax('reverse', output_train, output_ps);
output_test = mapminmax('reverse', output_test, output_ps);

% 性能指标计算
metrics = model_evaluation(output_train, trainPred, output_test, testPred);

% 结果可视化
result_visualization(output_train, trainPred, output_test, testPred, convergence);

toc

%% 子函数模块（仅显示修改部分）
function [bestX, fMin, convergence] = traditional_SSA(params, input, output)
    % 参数初始化
    pop = params.pop_size;
    dim = params.dim;
    max_iter = params.max_iter;
    lb = params.lb;
    ub = params.ub;
    p_percent = params.p_percent;
    
    % 传统初始化
    X = initialization(pop, dim, ub, lb);
    fit = arrayfun(@(i)fitness(X(i,:), input, output), 1:pop)';
    
    % 记录最优解
    [fMin, bestIdx] = min(fit);
    bestX = X(bestIdx, :);
    convergence = zeros(max_iter, 1);
    
    % 传统SSA主循环
    for t = 1:max_iter
        % 生产者数量
        pNum = round(pop * p_percent);
        [~, sortIdx] = sort(fit);
        
        %% 生产者阶段（探索阶段）
        for i = 1:pNum
            alpha = rand();
            X(sortIdx(i),:) = X(sortIdx(i),:) .* exp(-i/(alpha*max_iter));
            X(sortIdx(i),:) = simple_bound(X(sortIdx(i),:), lb, ub);
            fit(sortIdx(i)) = fitness(X(sortIdx(i),:), input, output);
        end
        
        %% 跟随者阶段（开发阶段）
        for i = (pNum+1):pop
            A = 2 * randi([0,1],1,dim) - 1;
            if i > pop/2
                % 随机飞行
                X(sortIdx(i),:) = randn(1,dim) .* exp((X(end,:)-X(sortIdx(i),:))/i^2);
            else
                % 向最优移动
                X(sortIdx(i),:) = bestX + abs(X(sortIdx(i),:)-bestX) * (A'/(A*A')) * ones(1,dim);
            end
            X(sortIdx(i),:) = simple_bound(X(sortIdx(i),:), lb, ub);
            fit(sortIdx(i)) = fitness(X(sortIdx(i),:), input, output);
        end
        
        %% 侦查者阶段（警戒机制）
        SD = 0.2; % 安全阈值
        R2 = rand();
        if R2 < SD
            dangerIdx = randperm(pop, floor(pop*0.2));
            X(dangerIdx,:) = initialization(length(dangerIdx), dim, ub, lb);
            fit(dangerIdx) = arrayfun(@(i)fitness(X(i,:), input, output), dangerIdx);
        end
        
        % 更新全局最优
        [currentMin, currentIdx] = min(fit);
        if currentMin < fMin
            fMin = currentMin;
            bestX = X(currentIdx, :);
        end
        convergence(t) = fMin;
        
        % 显示迭代信息
        fprintf('Iter %d: Best RMSE = %.4f, Params: [%d, %.4f, %d]\n',...
               t, fMin, round(bestX(1)), bestX(2), round(bestX(3)));
    end
end

function X = initialization(pop, dim, ub, lb)
    % 传统随机初始化
    X = lb + (ub - lb) .* rand(pop, dim);
    % 整数维度处理
    X(:,1) = round(X(:,1));
    X(:,3) = round(X(:,3));
end

function X = simple_bound(X, lb, ub)
    % 传统边界处理（直接截断）
    X = max(X, lb);
    X = min(X, ub);
    % 整数维度处理
    X(:,1) = round(X(:,1));
    X(:,3) = round(X(:,3));
end


%% 完整子函数实现
function [data_in, data_out] = data_loader(input_path, output_path)
    % 动态数据加载与清洗
    data_in = xlsread(input_path);
    data_out = xlsread(output_path);
    
    % 数据有效性检查
    valid_idx = all(~isnan(data_in),2) & ~isnan(data_out);
    data_in = data_in(valid_idx,:);
    data_out = data_out(valid_idx);
    
    % 数据分布检查
    if isempty(data_in) || isempty(data_out)
        error('加载的数据为空，请检查文件路径或数据内容');
    end
end

function [trainIdx, testIdx] = data_partition(total_size, train_size)
    % 按原始顺序划分数据集
    if total_size <= train_size
        error('训练样本数量不能超过数据总量');
    end
    trainIdx = 1:train_size;
    testIdx = (train_size + 1):total_size;
    
    % 保证测试集不为空
    if isempty(testIdx)
        error('测试集不能为空，请减少训练样本数量');
    end
end

function [train_norm, test_norm, ps] = normalized_data(data, trainIdx, testIdx)
    % 维度感知的归一化处理
    try
        if size(data,2) == 1 % 单变量输出
            [train_temp, ps] = mapminmax(data(trainIdx)', 0, 1);
            test_temp = mapminmax('apply', data(testIdx)', ps);
        else % 多变量输入
            [train_temp, ps] = mapminmax(data(trainIdx,:)', 0, 1);
            test_temp = mapminmax('apply', data(testIdx,:)', ps);
        end
    catch ME
        error('归一化过程出错: %s', ME.message);
    end
    train_norm = train_temp;
    test_norm = test_temp;
end

function error = fitness(params, input, output)
    % 增强的适应度函数（带交叉验证）
    persistent count
    if isempty(count), count = 0; end
    count = count + 1;
    
    % 参数解析
    hidden_units = round(params(1));
    learn_rate = params(2);
    max_epochs = round(params(3));
    
    % 网络架构构建
    layers = [...
        sequenceInputLayer(size(input{1},1))
        lstmLayer(hidden_units,'OutputMode','last')
        fullyConnectedLayer(1)
        regressionLayer()];
    
    % 交叉验证划分
    cv = cvpartition(length(input), 'HoldOut', 0.2);
    trainIdx = training(cv);
    valIdx = test(cv);
    
    % 数据准备
    XTrain = input(trainIdx);
    YTrain = output(trainIdx);
    XVal = input(valIdx);
    YVal = output(valIdx);
    
    % 训练配置
    options = trainingOptions('adam',...
        'MaxEpochs', max_epochs,...
        'InitialLearnRate', learn_rate,...
        'ValidationData', {XVal, YVal},...
        'ValidationFrequency', 30,...
        'Verbose',0);
    
    % 模型训练与验证
    try
        net = trainNetwork(XTrain, YTrain, layers, options);
        pred = predict(net, XVal);
        error = sqrt(mean((pred - YVal).^2));
    catch
        error = inf; % 训练失败时返回极大值
    end
    
    % 早停机制
    if count > 50 && error > 0.1
        error = error * 1.2; % 惩罚低效参数
    end
end

function metrics = model_evaluation(y_train, y_train_pred, y_test, y_test_pred)
    % 综合模型评估指标
    metrics = struct();
    
    % 训练集指标
    metrics.train.mae = mean(abs(y_train - y_train_pred));
    metrics.train.rmse = sqrt(mean((y_train - y_train_pred).^2));
    metrics.train.r2 = 1 - sum((y_train - y_train_pred).^2)/sum((y_train - mean(y_train)).^2);
    
    % 测试集指标
    metrics.test.mae = mean(abs(y_test - y_test_pred));
    metrics.test.rmse = sqrt(mean((y_test - y_test_pred).^2));
    metrics.test.r2 = 1 - sum((y_test - y_test_pred).^2)/sum((y_test - mean(y_test)).^2);
    
    % 控制台输出
    disp('===== 模型性能评估结果 =====')
    fprintf('训练集 - MAE: %.4f, RMSE: %.4f, R²: %.4f\n',...
           metrics.train.mae, metrics.train.rmse, metrics.train.r2);
    fprintf('测试集 - MAE: %.4f, RMSE: %.4f, R²: %.4f\n\n',...
           metrics.test.mae, metrics.test.rmse, metrics.test.r2);
end

function result_visualization(y_train, y_train_pred, y_test, y_test_pred, convergence)
    % 综合可视化模块
    figure('Units','normalized','Position',[0.1 0.1 0.8 0.6])
    
    % 训练集预测效果
    subplot(2,2,1)
    plot(y_train, 'b-', 'LineWidth',1.5)
    hold on
    plot(y_train_pred, 'r--', 'LineWidth',1.2)
    title('训练集预测对比')
    legend('真实值','预测值','Location','best')
    grid on
    
    % 测试集预测效果
    subplot(2,2,2)
    plot(y_test, 'b-', 'LineWidth',1.5)
    hold on
    plot(y_test_pred, 'r--', 'LineWidth',1.2)
    title('测试集预测对比')
    legend('真实值','预测值','Location','best') 
    grid on
    
    % 收敛曲线
    subplot(2,2,3)
    plot(convergence, 'r-o', 'LineWidth',1.5, 'MarkerFaceColor','r')
    title('优化算法收敛曲线')
    xlabel('迭代次数')
    ylabel('验证集RMSE')
    grid on
    
    % 误差分布直方图
    subplot(2,2,4)
    histogram(y_test - y_test_pred, 20, 'FaceColor','#0072BD')
    title('测试集误差分布')
    xlabel('预测误差')
    ylabel('频次')
    grid on
    
    % 保存图像
    saveas(gcf, 'result_visualization.png')
end    