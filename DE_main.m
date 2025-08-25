clear
close all

%% 数据读取与预处理
geshu = 500;
shuru = xlsread('second_input.xlsx');
shuchu = xlsread('second_output.xlsx');

nn = 1:size(shuru,1);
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

%% 差分进化参数设置
pop_size = 20;
max_iter = 200;
dim = 3;
ub = [200 0.05 100];
lb = [10 0.001 30];

[best_pos, best_fitness, ~] = DE(pop_size, max_iter, lb, ub, dim, @fitness);

zhongjian1_num = round(best_pos(1));
xue = best_pos(2);
epochs = round(best_pos(3));

%% 构建并训练LSTM模型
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

%% 模型预测
net = resetState(net);
[~,Ytrain] = predictAndUpdateState(net,inputn);
test_simu = mapminmax('reverse',Ytrain,dd);
rmse_train = sqrt(mean((test_simu - output_train).^2));

inputn_test = mapminmax('apply',input_test,bb);
[net,Ytest] = predictAndUpdateState(net,inputn_test);
test_simu1 = mapminmax('reverse',Ytest,dd);
error1 = test_simu1 - output_test;
rmse_test = sqrt(mean((test_simu1 - output_test).^2));

%% 可视化预测结果
figure
plot(output_train)
hold on
plot(test_simu,'.-','LineWidth',1)
legend(["True" "Predicted"])
title("Training Set Prediction")

figure
plot(output_test)
hold on
plot(test_simu1,'.-','LineWidth',1)
legend(["True" "Predicted"])
title("Test Set Prediction")

%% 性能指标
num = size(output_test,2);
error = test_simu1 - output_test;
mae = sum(abs(error)) / num;
me = sum(error) / num;
mse = sum(error.^2) / num;
rmse = sqrt(mse);
R2 = 1 - sum((output_test - test_simu1).^2) / sum((output_test - mean(output_test)).^2);

disp(' ')
disp('-----------------DE-LSTM 结果--------------------------')
disp(['平均绝对误差 MAE：', num2str(mae)])
disp(['平均误差 ME：', num2str(me)])
disp(['均方根误差 RMSE：', num2str(rmse)])
disp(['决定系数 R²：', num2str(R2)])
disp(['LSTM 单元数：', num2str(zhongjian1_num)])
disp(['学习率：', num2str(xue)])
disp(['训练迭代数：', num2str(epochs)])

%% DE函数句柄所用的适应度函数
function score = fitness(param)
    global inputn outputn shuru_num shuchu_num
    znum = round(param(1));
    lr = param(2);
    epoch = round(param(3));
    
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
    
    try
        net = trainNetwork(inputn,outputn,layers,options);
        [~, Y] = predictAndUpdateState(resetState(net), inputn);
        Y = mapminmax('reverse', Y, mapminmax([outputn], 0, 1));
        score = sqrt(mean((Y - outputn).^2)); % 训练集 RMSE
    catch
        score = inf;
    end
end
