clear
close all
%% 数据读取
tic
geshu = 640; % 训练集的个数

% 读取数据
shuru = xlsread('1first_input.xlsx');
shuchu = xlsread('1first_output.xlsx');

% 数据划分（按顺序）
nn = 1:size(shuru,1); % 正常排序
input_train = shuru(nn(1:geshu),:);
input_train = input_train';
output_train = shuchu(nn(1:geshu),:);
output_train = output_train';
input_test = shuru(nn((geshu+1):end),:);
input_test = input_test';
output_test = shuchu(nn((geshu+1):end),:);
output_test = output_test';

% 样本输入输出数据归一化
[aa, bb] = mapminmax([input_train input_test]);
[cc, dd] = mapminmax([output_train output_test]);
global inputn outputn shuru_num shuchu_num
[inputn, inputps] = mapminmax('apply', input_train, bb);
[outputn, outputps] = mapminmax('apply', output_train, dd);
shuru_num = size(input_train,1); % 输入维度
shuchu_num = 1;  % 输出维度

%% GOOSE算法优化LSTM参数
SearchAgents = 20;    % 种群数量
Max_IT = 200;         % 最大迭代次数
dim = 3;              % 优化参数维度
ub = [200 0.05 100];  % 参数上界 [隐藏单元, 学习率, 迭代次数]
lb = [10 0.001 30];   % 参数下界

% 运行GOOSE算法
[Best_pos, Best_score, Cong_Curve] = GOOSE(SearchAgents, Max_IT, ub, lb, dim, @fitness);

% 提取最优参数
zhongjian1_num = round(Best_pos(1));  % LSTM隐藏单元数
xue = Best_pos(2);                    % 学习率
epochs = round(Best_pos(3));          % 训练迭代次数

%% LSTM模型建立与训练
layers = [ ...
    sequenceInputLayer(shuru_num)    % 输入层
    lstmLayer(round(zhongjian1_num)) % LSTM层
    fullyConnectedLayer(shuchu_num)  % 全连接层
    regressionLayer];

options = trainingOptions('adam', ...   % 梯度下降
    'MaxEpochs', epochs, ...            % 最大迭代次数
    'GradientThreshold', 1, ...         % 梯度阈值
    'InitialLearnRate', xue, ...
    'Verbose', 0, ...
    'Plots', 'training-progress');      % 学习率

%% 训练LSTM
net = trainNetwork(inputn, outputn, layers, options);

%% 预测
net = resetState(net); % 重置网络状态
[~, Ytrain] = predictAndUpdateState(net, inputn);
test_simu = mapminmax('reverse', Ytrain, dd); % 反归一化
rmse = sqrt(mean((test_simu - output_train).^2)); % 训练集

% 测试集样本输入输出数据归一化
inputn_test = mapminmax('apply', input_test, bb);
[net, an] = predictAndUpdateState(net, inputn_test);
test_simu1 = mapminmax('reverse', an, dd); % 反归一化
error1 = test_simu1 - output_test; % 测试集预测误差

% 计算均方根误差 (RMSE)
rmse1 = sqrt(mean((test_simu1 - output_test).^2)); % 测试集

%% 画图
% 训练集预测效果
figure
plot(output_train)
hold on
plot(test_simu, '.-', 'LineWidth', 1)
hold off
legend(["True Value", "Predicted Value"])
xlabel("Sample")
title("Training Sets")

% 测试集预测效果
figure
plot(output_test)
hold on
plot(test_simu1, '.-', 'LineWidth', 1)
hold off
legend(["True Value", "Predicted Value"])
xlabel("Sample")
title("Test Sets")

% 收敛曲线
figure
plot(Cong_Curve, 'LineWidth', 2)
xlabel('Iteration')
ylabel('Best RMSE')
title('GOOSE Convergence Curve')

% 性能指标计算
num = size(output_test, 2); % 统计样本总数
error = test_simu1 - output_test; % 计算误差
mae = sum(abs(error)) / num; % 平均绝对误差
me = sum(error) / num; % 平均误差
mse = sum(error .* error) / num; % 均方误差
rmse = sqrt(mse); % 均方误差根
R2 = 1 - sum((output_test - test_simu1).^2) / sum((output_test - mean(output_test)).^2);

% 输出结果
disp(' ')
disp('----------------------------------------------------------')
disp(['平均绝对误差mae为：            ', num2str(mae)])
disp(['平均误差me为：            ', num2str(me)])
disp(['均方误差根rmse为：             ', num2str(rmse)])
disp(['决定系数R²为：             ', num2str(R2)])
disp(['中间层节点数：            ', num2str(zhongjian1_num)])
disp(['学习率：             ', num2str(xue)])
disp(['训练迭代数：             ', num2str(epochs)])
toc
disp(['运行时间: ', num2str(toc)]);