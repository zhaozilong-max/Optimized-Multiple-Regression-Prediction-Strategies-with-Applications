clear
close  all
%% 数据读取
tic
geshu=500;%训练集的个数
%读取数据
shuru=xlsread('second_input.xlsx');
shuchu=xlsread('second_output.xlsx');
% nn = randperm(size(shuru,1));%随机排序
nn=1:size(shuru,1);%正常排序
input_train =shuru(nn(1:geshu),:);
input_train=input_train';
output_train=shuchu(nn(1:geshu),:);
output_train=output_train';
input_test =shuru(nn((geshu+1):end),:);
input_test=input_test';
output_test=shuchu(nn((geshu+1):end),:); 
output_test=output_test';
%样本输入输出数据归一化
[aa,bb]=mapminmax([input_train input_test]);
[cc,dd]=mapminmax([output_train output_test]);
global inputn outputn shuru_num shuchu_num
[inputn,inputps]=mapminmax('apply',input_train,bb);
[outputn,outputps]=mapminmax('apply',output_train,dd);
shuru_num = size(input_train,1); % 输入维度
shuchu_num = 1;  % 输出维度
%%
% 1. 寻找最佳参数
pop_size=20;                   %初始化群体个数
dim=3;                   %初始化群体维数，
max_iter=200;                 %初始化群体最迭代次数
ub=[200 0.05 100];      %上限  % 中间层神经元个数
lb=[10 0.001 30];       %下限  % 学习率
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
Q=[100 0.02 70];

convergence_curve=zeros(max_iter,1);
TotalBest=inf;
TotalPosition=[];
groups = 4;
sizepop = pop_size/groups;

for g = 1:groups
  group(g).X=initialization(sizepop,dim,ub,lb);
  group(g).sizepop = sizepop;
  group(g).Best_X=zeros(1,dim);
  group(g).Best_Score=inf;
end

for g = 1:groups
    for i=1:group(g).sizepop
        group(g).Pop_Fit(i)=fitness(group(g).X(i,:));
        if group(g).Pop_Fit(i)<group(g).Best_Score
          group(g).Best_Score= group(g).Pop_Fit(i);
          group(g).Best_X= group(g).X(i,:);
        end
    end
    group(g).MX=group(g).X(:,:);
end

%MX is an intermediate variable that stores the evolved X value, and assigns the value to X if MX is better than X after calculation.MX=X(:,:);


%%Main loop
for It=1:max_iter
 for g = 1:groups 
      if rem(It,5) == 0
          Pbest=zeros(groups,dim);
          Pbest(1,:)=group(1).Best_X(1,:);
          Pbest(2,:)=group(2).Best_X(1,:);
          Pbest(3,:)=group(3).Best_X(1,:);
          Pbest(4,:)=group(4).Best_X(1,:);
           RH = int8(rand*sizepop);
           RE = RH+int8(rand*(sizepop/4));
           RH = max(1,min(sizepop,RH));
           RE = max(1,min(sizepop,RE));
           for r = RH:RE
              for d=1:dim
               r4=rand();
              if r4<1/5
               group(g).X(r,d) = group(g).X(r,d)+(Pbest(1,d)-group(g).X(r,d))*rand;
              end
              if 1/5<=r4<2/5
               group(g).X(r,d) = group(g).X(r,d)+((Pbest(1,d)+Pbest(2,d))/2-group(g).X(r,d))*rand;
              end
              if 2/5<=r4<3/5
               group(g).X(r,d) = group(g).X(r,d)+((Pbest(1,d)+Pbest(2,d)+Pbest(3,d))/3-group(g).X(r,d))*rand;
              end
              if 3/5<=r4<4/5
               group(g).X(r,d) = group(g).X(r,d)+((Pbest(1,d)+Pbest(2,d)+Pbest(3,d)+Pbest(4,d))/4-group(g).X(r,d))*rand;
              end
              if 4/5<=r4<1
               group(g).X(r,d) = group(g).X(r,d)+(TotalPosition(d)-group(g).X(r,d))*rand;
              end
             end
           end
      end  
    t=1-It/max_iter;
    t2=1+It/max_iter;
    a=2*cos(2*pi*rand)*t;          %U
    b=2*Vshape(2*pi*rand)*t;     %V
    A=(2*rand-1)*a;
    B=(2*rand-1)*b;
    %% Exploration:
    if rand>0.5
        for i=1:group(g).sizepop
            if rand>=0.5
                u1= unifrnd(-a,a,1,dim);
                u2=A*(group(g).X(i,:)-group(g).X(randperm(group(g).sizepop,1),:));
                group(g).MX(i,:)=group(g).X(i,:)+u1+u2;
            else
                v1= unifrnd(-b,b,1,dim);
                v2=B*(group(g).X(i,:)-mean(group(g).X));
                group(g).MX(i,:)=group(g).X(i,:)+v1+v2;
            end
        end
        
        group(g).MX = boundaryCheck(group(g).MX, lb, ub);
        for i=1:group(g).sizepop
            if  isnan(group(g).MX(i,:))
                 group(g).MX(i,:)=Q;
            end
            New_Fit=fitness(group(g).MX(i,:));
            if New_Fit<group(g).Pop_Fit(i)
                group(g).Pop_Fit(i)=New_Fit;
                group(g).X(i,:)=group(g).MX(i,:);
            end
            if New_Fit<group(g).Best_Score
                group(g).Best_Score=New_Fit;
                group(g).Best_X=group(g).MX(i,:);
            end
        end
        
        %% Exploitation:
    else
        vel=1.5;
        M=2.5;
        L=0.2 + (2-0.2) * rand();
        r=M*vel^2/L;
        Captureability=1/(r*t2);clear
        u=0.15;%0.2
        
        for i=1:group(g).sizepop
            if Captureability> u
                delta=Captureability.*abs(group(g).X(i,:)-group(g).Best_X);
                group(g).MX(i,:)=t*delta.*(group(g).X(i,:)-group(g).Best_X)+group(g).X(i,:);
            else
                P=Levy(dim);
                group(g).MX(i,:)=group(g).Best_X-(group(g).Best_X-group(g).X(i,:)).*P*t;
            end
        end
        
        group(g).MX = boundaryCheck(group(g).MX, lb, ub);
        for i=1:group(g).sizepop
            if  isnan(group(g).MX(i,:))
                 group(g).MX(i,:)=Q;
            end
            New_Fit=fitness(group(g).MX(i,:));
            if New_Fit<group(g).Pop_Fit(i)
                group(g).Pop_Fit(i)=New_Fit;
                group(g).X(i,:)=group(g).MX(i,:);
            end
            if New_Fit<group(g).Best_Score
                group(g).Best_Score=New_Fit;
                group(g).Best_X=group(g).MX(i,:);
            end
        end
    end
   if group(g).Best_Score<TotalBest
         TotalPosition=group(g).Best_X;
         TotalBest=group(g).Best_Score;
   end
 end
    convergence_curve(It)=TotalBest;
end
zhongjian1_num = round(TotalPosition(1));  
xue = TotalPosition(2);
epochs= round(TotalPosition(3));  
%% 模型建立与训练
layers = [ ...
    sequenceInputLayer(shuru_num)    % 输入层
    lstmLayer(round(zhongjian1_num))        % LSTM层
    fullyConnectedLayer(shuchu_num)  % 全连接层
    regressionLayer];
 
options = trainingOptions('adam', ...   % 梯度下降
    'MaxEpochs',epochs, ...                % 最大迭代次数
    'GradientThreshold',1, ...         % 梯度阈值 
    'InitialLearnRate',xue,...
    'Verbose',0, ...
    'Plots','training-progress');            % 学习率
%% 训练LSTM
net = trainNetwork(inputn,outputn,layers,options);
%% 预测
net = resetState(net);% 网络的更新状态可能对分类产生了负面影响。重置网络状态并再次预测序列。
[~,Ytrain]= predictAndUpdateState(net,inputn);
test_simu=mapminmax('reverse',Ytrain,dd);%反归一化
rmse = sqrt(mean((test_simu-output_train).^2));   % 训练集
%测试集样本输入输出数据归一化
inputn_test=mapminmax('apply',input_test,bb);
[net,an]= predictAndUpdateState(net,inputn_test);
test_simu1=mapminmax('reverse',an,dd);%反归一化
error1=test_simu1-output_test;%测试集预测-真实
%计算均方根误差 (RMSE)。
rmse1 = sqrt(mean((test_simu1-output_test).^2));  % 测试集
%% 画图

%将预测值与测试数据进行比较。
figure
plot(output_train)
hold on
plot(test_simu,'.-','LineWidth',1)
hold off
legend(["True Value" "Predicted Value"])
xlabel("Sample")
title("Training Sets")


figure
plot(output_test)
hold on
plot(test_simu1,'.-','LineWidth',1)
hold off
legend(["True Value" "Predicted Value"])
xlabel("Sample")
title("Test Sets")


 % 真实数据，行数代表特征数，列数代表样本数output_test = output_test;
T_sim_optimized = test_simu1;  % 仿真数据

num=size(output_test,2);%统计样本总数
error=T_sim_optimized-output_test;  %计算误差
mae=sum(abs(error))/num; %计算平均绝对误差
me=sum((error))/num; %计算平均绝对误差
mse=sum(error.*error)/num;  %计算均方误差
rmse=sqrt(mse);     %计算均方误差根
% R2=r*r;
tn_sim = T_sim_optimized';
tn_test =output_test';
N = size(tn_test,1);
R2=1-sum((tn_test-tn_sim).^2)/sum((tn_test-sum(tn_test)/N).^2);
disp(' ')
disp('----------------------------------------------------------')
disp(['平均绝对误差mae为：            ',num2str(mae)])
disp(['平均误差me为：            ',num2str(me)])
disp(['均方误差根rmse为：             ',num2str(rmse)])
disp(['决定系数R²为：             ',num2str(R2)])
disp(['中间层节点数：            ',num2str(zhongjian1_num)])
disp(['学习率：             ',num2str(xue)])
disp(['训练迭代数：             ',num2str(epochs)])
toc
disp(['运行时间: ',num2str(toc)]);
%%
function o=Levy(d)
beta=1.5;
sigma=(gamma(1+beta)*sin(pi*beta/2)/(gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
u=randn(1,d)*sigma;
v=randn(1,d);
step=u./abs(v).^(1/beta);
o=step;
end

%%
function Positions=initialization(SearchAgents_no,dim,ub,lb)

Boundary_no= size(ub,2); 
if Boundary_no==1
    Positions=rand(SearchAgents_no,dim).*(ub-lb)+lb;  
end
if Boundary_no>1
    for i=1:dim
        ub_i=ub(i);
        lb_i=lb(i);
        Positions(:,i)=rand(SearchAgents_no,1).*(ub_i-lb_i)+lb_i;  
    end
end
end

%%
function [ X ] = boundaryCheck(X, lb, ub)

for i=1:size(X,1)
    FU=X(i,:)>ub;
    FL=X(i,:)<lb;
    X(i,:)=(X(i,:).*(~(FU+FL)))+ub.*FU+lb.*FL;
end
end

%%
function m=Vshape(t)
m=((-1/pi)*t+1).*(t>0 & t<pi)+((1/pi)*t-1).*(t>=pi & t<2*pi);
end
















