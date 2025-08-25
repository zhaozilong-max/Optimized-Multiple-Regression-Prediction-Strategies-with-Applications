clear
close all

%% 数据读取
geshu=500;
shuru=xlsread('second_input');
shuchu=xlsread('second_output');

nn=1:size(shuru,1); % 正常顺序
input_train = shuru(nn(1:geshu),:)';
output_train = shuchu(nn(1:geshu),:)';
input_test = shuru(nn((geshu+1):end),:)';
output_test = shuchu(nn((geshu+1):end),:)';

[~,bb] = mapminmax([input_train input_test]);
[~,dd] = mapminmax([output_train output_test]);
global inputn outputn shuru_num shuchu_num
[inputn,~] = mapminmax('apply',input_train,bb);
[outputn,~] = mapminmax('apply',output_train,dd);
shuru_num = size(input_train,1);
shuchu_num = 1;

%% GA参数设置
pop_size = 20;
dim = 3;
max_iter = 200;
ub = [200 0.05 100];
lb = [10 0.001 30];
Pc = 0.9;
Pm = 0.1;

% 初始化种群
pop = repmat(lb, pop_size, 1) + rand(pop_size, dim) .* repmat((ub - lb), pop_size, 1);
fitness = zeros(pop_size, 1);

% 初始适应度
for i = 1:pop_size
    fitness(i) = fitness_fn(pop(i, :));
end

% 初始化精英
[best_fitness, best_idx] = min(fitness);
best_sol = pop(best_idx, :);
curve = zeros(1, max_iter);

% 迭代开始
for gen = 1:max_iter
    % 轮盘赌选择
    prob = 1 ./ (fitness + 1e-8);
    if any(~isfinite(prob)) || sum(prob) == 0
        prob = ones(size(fitness)) / length(fitness);
    else
        prob = prob / sum(prob);
    end
    idx = randsample(1:pop_size, pop_size, true, prob);
    selected = pop(idx, :);

    % 单点交叉
    for i = 1:2:pop_size-1
        if rand < Pc
            cp = randi([1, dim-1]);
            temp = selected(i, 1:cp);
            selected(i, 1:cp) = selected(i+1, 1:cp);
            selected(i+1, 1:cp) = temp;
        end
    end

    % 变异
    for i = 1:pop_size
        for d = 1:dim
            if rand < Pm
                selected(i,d) = lb(d) + rand * (ub(d) - lb(d));
            end
        end
    end

    % 更新适应度
    for i = 1:pop_size
        fit = fitness_fn(selected(i, :));
        if fit < fitness(i)
            fitness(i) = fit;
            pop(i,:) = selected(i,:);
        end
    end

    [cur_fit, cur_idx] = min(fitness);
    if cur_fit < best_fitness
        best_fitness = cur_fit;
        best_sol = pop(cur_idx, :);
    end
    curve(gen) = best_fitness;
end

% 获取最优参数
zhongjian1_num = round(best_sol(1));
xue = best_sol(2);
epochs = round(best_sol(3));

%% 模型建立与训练
layers = [
    sequenceInputLayer(shuru_num)
    lstmLayer(zhongjian1_num)
    fullyConnectedLayer(shuchu_num)
    regressionLayer
];

options = trainingOptions('adam', ...
    'MaxEpochs',epochs, ...
    'GradientThreshold',1, ...
    'InitialLearnRate',xue, ...
    'Verbose',0, ...
    'Plots','training-progress');

net = trainNetwork(inputn,outputn,layers,options);

%% 预测
net = resetState(net);
[~,Ytrain]= predictAndUpdateState(net,inputn);
test_simu=mapminmax('reverse',Ytrain,dd);

inputn_test=mapminmax('apply',input_test,bb);
[net,an]= predictAndUpdateState(net,inputn_test);
test_simu1=mapminmax('reverse',an,dd);

%% 误差分析
error=test_simu1-output_test;
num = size(output_test,2);
mae = sum(abs(error))/num;
me = sum(error)/num;
mse = sum(error.^2)/num;
rmse = sqrt(mse);
R2 = 1 - sum((output_test - test_simu1).^2) / sum((output_test - mean(output_test)).^2);

%% 画图
figure
plot(output_train); hold on
plot(test_simu,'.-','LineWidth',1)
legend(["True" "Predicted"])
title("Training Sets")

figure
plot(output_test); hold on
plot(test_simu1,'.-','LineWidth',1)
legend(["True" "Predicted"])
title("Test Sets")

%% 输出结果
disp(' ')
disp('---------------- GA-LSTM 结果 ----------------')
disp(['平均绝对误差 MAE：',num2str(mae)])
disp(['平均误差 ME：',num2str(me)])
disp(['均方根误差 RMSE：',num2str(rmse)])
disp(['决定系数 R²：',num2str(R2)])
disp(['LSTM 单元数：',num2str(zhongjian1_num)])
disp(['学习率：',num2str(xue)])
disp(['训练迭代数：',num2str(epochs)])

%% 内嵌适应度函数
function score = fitness_fn(param)
    global inputn outputn shuru_num shuchu_num
    znum = round(param(1));
    lr = param(2);
    epoch = round(param(3));

    try
        layers = [
            sequenceInputLayer(shuru_num)
            lstmLayer(znum)
            fullyConnectedLayer(shuchu_num)
            regressionLayer
        ];
        options = trainingOptions('adam', ...
            'MaxEpochs',epoch, ...
            'GradientThreshold',1, ...
            'InitialLearnRate',lr, ...
            'Verbose',false);
        net = trainNetwork(inputn,outputn,layers,options);
        [~, Y] = predictAndUpdateState(resetState(net), inputn);
        Y = mapminmax('reverse', Y, mapminmax([outputn], 0, 1));
        score = sqrt(mean((Y - outputn).^2));
    catch
        score = 1e6;
    end
end
