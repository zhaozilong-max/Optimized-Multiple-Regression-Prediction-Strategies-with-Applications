clear; close all; clc;
%% 维度修正版ISSA-LSTM参数优化框架
tic
%% 数据预处理增强模块（关键修正点）
% 数据路径配置
input_path = 'second_input.xlsx';
output_path = 'second_output.xlsx';

% 动态数据划分
geshu = 500;  
[shuru, shuchu] = data_loader(input_path, output_path);
[trainIdx, testIdx] = data_partition(size(shuru,1), geshu);

% 改进的标准化处理（维度修正）
[input_train, input_test, input_ps] = normalized_data(shuru, trainIdx, testIdx);
[output_train, output_test, output_ps] = normalized_data(shuchu, trainIdx, testIdx);

% +++ 关键维度调整 +++ 
input_train = reshape(input_train, [size(input_train,1), size(input_train,2)]); % 调整为特征×样本
input_test = reshape(input_test, [size(input_test,1), size(input_test,2)]);

% 调整 output_train 和 output_test 的维度为 [样本数, 1]
output_train = output_train';
output_test = output_test';

% 将输入数据转换为元胞数组
input_train = num2cell(input_train, 1);
input_test = num2cell(input_test, 1);

%% ISSA参数优化核心模块
% 超参数配置
opt_params = struct(... 
    'pop_size', 20, ...     
    'max_iter', 200, ...    
    'dim', 3, ...           
    'lb', [10, 0.001, 30],... 
    'ub', [200, 0.05, 100],...
    'p_percent', 0.2 ...
);

% 运行改进的ISSA优化
[best_params, convergence] = improved_ISSA(opt_params, input_train, output_train);

%% LSTM模型构建与验证模块（维度修正）
% 参数解包
hidden_units = round(best_params(1));
learn_rate = best_params(2);
max_epochs = round(best_params(3));

% 动态网络架构
layers = [... 
    sequenceInputLayer(size(input_train{1}, 1))  % 自动匹配特征数 
    lstmLayer(hidden_units, 'OutputMode', 'last')
    fullyConnectedLayer(1)
    regressionLayer()];

% 修正后的训练配置
options = trainingOptions('adam', ...
    'MaxEpochs', max_epochs,... 
    'LearnRateSchedule','piecewise',... 
    'LearnRateDropPeriod', floor(max_epochs/2),... 
    'LearnRateDropFactor',0.5,... 
    'ValidationData', {input_test, output_test},... 
    'ValidationFrequency', 30,... 
    'Plots','training-progress',... 
    'Verbose',0);

% 打印数据维度进行调试
disp(['input_train 维度: ', num2str(size(input_train))]);
disp(['output_train 维度: ', num2str(size(output_train))]);

% 模型训练与验证
[net, trainInfo] = trainNetwork(input_train, output_train, layers, options);

%% 结果可视化与评估模块（维度修正）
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

%% 关键子函数实现（已修正维度处理）
function [data_in, data_out] = data_loader(input_path, output_path)
    % 动态数据加载
    data_in = xlsread(input_path);
    data_out = xlsread(output_path);
    
    % 数据清洗加强版
    valid_idx = all(~isnan(data_in),2) & ~isnan(data_out);
    data_in = data_in(valid_idx,:);
    data_out = data_out(valid_idx);
end

function [trainIdx, testIdx] = data_partition(total_size, train_size)
    % 按顺序划分训练集和测试集
    if total_size <= train_size
        error('训练样本数量超过数据总量');
    end
    trainIdx = 1:train_size;  % 前 train_size 个作为训练集
    testIdx = train_size+1:total_size;  % 剩下的作为测试集
end

function [train_norm, test_norm, ps] = normalized_data(data, trainIdx, testIdx)
    % 维度感知的归一化处理
    if size(data,2) == 1 % 输出数据特殊处理
        [train_temp, ps] = mapminmax(data(trainIdx)', 0, 1);  % 保持行向量
        test_temp = mapminmax('apply', data(testIdx)', ps);
    else % 输入数据处理
        [train_temp, ps] = mapminmax(data(trainIdx,:)', 0, 1);
        test_temp = mapminmax('apply', data(testIdx,:)', ps);
    end
    train_norm = train_temp;
    test_norm = test_temp;
end

%% 改进的ISSA优化算法（保留Levy飞行和其他更新策略）
function [best_params, convergence] = improved_ISSA(params, input, output)
    % 参数初始化
    pop = params.pop_size;
    dim = params.dim;
    max_iter = params.max_iter;
    lb = params.lb;
    ub = params.ub;
    p_percent = params.p_percent;
    
    % 初始化种群
    x = zeros(pop, dim);
    for i = 1:pop
        x(i, 1) = randi([lb(1), ub(1)]);    % 整数维度
        x(i, 2) = lb(2) + (ub(2)-lb(2))*rand;  % 浮动维度
        x(i, 3) = randi([lb(3), ub(3)]);    % 整数维度
    end

    % 计算适应度
    fit = arrayfun(@(i) fitness(x(i, :), input, output), 1:pop);
    
    % 初始化最优解
    [fMin, bestI] = min(fit);  % 最优适应度
    bestX = x(bestI, :);  % 最优解

    % 初始化收敛曲线
    convergence = zeros(max_iter, 1);

    % 迭代过程：只保留Levy飞行更新
    for t = 1:max_iter
        % 侦查者阶段：Levy飞行更新
        c = randperm(pop);  % 随机排列
        b = c(1:round(pop * 0.2));  % 选择20%个体进行Levy飞行

        for j = 1 : length(b)
            levy_step = Levy(dim, t, max_iter);  % 使用Levy飞行
            x(b(j), :) = levy_step .* bestX + abs(x(b(j), :) - levy_step .* bestX);  % Levy飞行更新
            x(b(j), :) = boundary_check(x(b(j), :), lb, ub);  % 边界检查
            fit(b(j)) = fitness(x(b(j), :), input, output);  % 重新计算适应度
        end

        % 更新最优解
        [fMin, bestI] = min(fit);
        bestX = x(bestI, :);

        % 记录收敛曲线
        convergence(t) = fMin;

        % 输出当前迭代信息
        fprintf('Iter %d: Best RMSE = %.4f, Params: [%d, %.4f, %d]\n', t, fMin, round(bestX(1)), bestX(2), round(bestX(3)));
    end

    % 输出最终最优参数
    best_params = bestX;
end

function levy = Levy(dim, t, M)
    if t < 0.3 * M
        theta = 1.9;
    elseif t < 0.7 * M
        theta = 1.5;
    else
        theta = 1.1;
    end
    sigma = (gamma(1 + theta) * sin(pi * theta / 2) / (gamma((1 + theta) / 2) * theta * 2^((theta - 1) / 2)))^(1 / theta);
    r1 = randn(1, dim);  % 随机数生成
    r2 = randn(1, dim);  % 随机数生成
    levy = sigma * (r1 ./ abs(r2).^(1 / theta));  % Levy步长
end

function x = boundary_check(x, lb, ub)
    % 改进的反射边界处理，增加向大参数边界移动的倾向
    for i = 1:size(x,1)
        for j = 1:size(x,2)
            if x(i,j) < lb(j)
                over = lb(j) - x(i,j);
                % 修改此处，让超出小边界的个体反射到靠近大边界的位置
                x(i,j) = ub(j) - mod(over, ub(j)-lb(j)); 
            elseif x(i,j) > ub(j)
                over = x(i,j) - ub(j);
                x(i,j) = ub(j) - mod(over, ub(j)-lb(j));
            end
        end
    end
    % 整数维度处理
    x(:,1) = round(x(:,1));
    x(:,3) = round(x(:,3));
    % 学习率裁剪
    x(:,2) = max(min(x(:,2),ub(2)),lb(2));
end

function error = fitness(params, input, output)
    % 增强的适应度函数
    persistent count
    if isempty(count), count = 0; end
    count = count + 1;
    
    % 参数解析
    hidden_units = round(params(1));
    learn_rate = params(2);
    max_epochs = round(params(3));
    
    % 网络构建
    layers = [... 
        sequenceInputLayer(size(input{1}, 1))
        lstmLayer(hidden_units, 'OutputMode','last')
        fullyConnectedLayer(1)
        regressionLayer];
    
    % 验证集随机划分，增加随机性
    val_idx = randperm(length(input), floor(length(input)*0.2));
    train_idx = setdiff(1:length(input), val_idx);
    
    % 确保数据维度正确
    input_train = input(train_idx);
    output_train = output(train_idx, :);
    input_val = input(val_idx);
    output_val = output(val_idx, :);
    
    % 训练配置
    options = trainingOptions('adam', ...
        'MaxEpochs', max_epochs,... 
        'InitialLearnRate', learn_rate,...
        'ValidationData', {input_val, output_val},...
        'ValidationFrequency', 30,... 
        'Verbose',0);
    
    % 交叉验证训练
    try
        net = trainNetwork(input_train, output_train, layers, options);
        pred = predict(net, input_val);
        error = sqrt(mean((pred - output_val).^2));
    catch ME
        fprintf('训练出错: %s\n', ME.message);
        error = 1e3;  % 处理异常情况
    end
    
    % 早停机制：增加对小参数的惩罚
    if count > 50 && (hidden_units < 50 || max_epochs < 60)
        error = error * 1.5;
    end
end

function metrics = model_evaluation(y_train, y_train_pred, y_test, y_test_pred)
    % 综合指标计算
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
    disp('===== 模型性能评估 =====')
    fprintf('训练集 - MAE: %.4f, RMSE: %.4f, R²: %.4f\n',...
           metrics.train.mae, metrics.train.rmse, metrics.train.r2);
    fprintf('测试集 - MAE: %.4f, RMSE: %.4f, R²: %.4f\n',...
           metrics.test.mae, metrics.test.rmse, metrics.test.r2);
end

function result_visualization(y_train, y_train_pred, y_test, y_test_pred, convergence)
    % 综合可视化
    figure('Units','normalized','Position',[0.1 0.1 0.8 0.6])
    
    % 训练集预测效果
    subplot(2,2,1)
    plot(y_train, 'LineWidth',1.5)
    hold on
    plot(y_train_pred, '--', 'LineWidth',1.2)
    title('训练集预测效果')
    legend('真实值', '预测值')
    grid on
    
    % 测试集预测效果
    subplot(2,2,2)
    plot(y_test, 'LineWidth',1.5)
    hold on
    plot(y_test_pred, '--', 'LineWidth',1.2)
    title('测试集预测效果')
    legend('真实值', '预测值') 
    grid on
    
    % 收敛曲线
    subplot(2,2,3)
    plot(convergence, 'r-o', 'LineWidth',1.5)
    title('优化收敛曲线')
    xlabel('迭代次数')
    ylabel('验证集RMSE')
    grid on
    
    % 误差分布
    subplot(2,2,4)
    histogram(y_test - y_test_pred, 20)
    title('测试集误差分布')
    xlabel('预测误差')
    ylabel('频次')
    grid on
end
