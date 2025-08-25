%% 适应度函数（fitness.m）
function result = fitness1(pop)
global inputn outputn fixed_val_idx

% 参数离散化处理（关键修改）
pop(1) = round(max(min(pop(1), 200), 10));  % 隐藏层节点数限制在[10,200]
pop(2) = max(min(pop(2), 0.05), 0.001);     % 学习率限制
pop(3) = round(max(min(pop(3), 100), 30));  % 迭代次数限制

% 使用固定验证集（关键修改）
train_idx = setdiff(1:size(inputn,2), fixed_val_idx);
xunx = inputn(:, train_idx);
xuny = outputn(:, train_idx);
cex = inputn(:, fixed_val_idx);
cey = outputn(:, fixed_val_idx);

% LSTM结构保持原有
layers = [ ...
    sequenceInputLayer(size(xunx,1))
    lstmLayer(pop(1))
    fullyConnectedLayer(1)
    regressionLayer];

options = trainingOptions('adam', ...
    'MaxEpochs', pop(3), ...
    'GradientThreshold', 1, ...
    'InitialLearnRate', pop(2), ...
    'Verbose', 0);

% 训练与验证
net = trainNetwork(xunx, xuny, layers, options);
Ypred = predict(net, cex);
result = mse(Ypred, cey);
end
