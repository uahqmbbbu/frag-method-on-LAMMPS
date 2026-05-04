% 加载数据
% 格式: ID MolID Type Charge X Y Z
data_int = load("inter.atoms");
data_amb = load("lammps.atoms");

% 1. 检查维度是否一致
if size(data_int) ~= size(data_amb)
    error('原子数量或列数不匹配！');
end

% 2. 提取需要比较的列 (排除第二列 MoleculeID)
% 比较: ID(1), Type(3), Charge(4), X(5), Y(6), Z(7)
cols_to_compare = [1, 3, 4, 5, 6, 7];
diff_matrix = data_int(:, cols_to_compare) - data_amb(:, cols_to_compare);

% 3. 设置精度阈值 (考虑到浮点数舍入误差)
tol = 1e-3; 

% 检查各项差异
id_diff = any(diff_matrix(:, 1) != 0);
type_diff = any(diff_matrix(:, 2) != 0);
charge_diff = find(abs(diff_matrix(:, 3)) > tol);
coord_diff = find(any(abs(diff_matrix(:, 4:6)) > tol, 2));

% --- 输出结果 ---
fprintf('--- 比较结果 ---\n');
if id_diff, disp('警告: 原子 ID 顺序不一致！'); end
if type_diff, disp('警告: 原子类型 (Type) 编号不一致！'); end

if isempty(charge_diff)
    disp('电荷 (Charge) 一致');
else
    fprintf('警告: 发现 %d 个原子的电荷不匹配\n', length(charge_diff));
end

if isempty(coord_diff)
    disp('坐标 (X Y Z) 一致');
else
    fprintf('警告: 发现 %d 个原子的坐标差异超过阈值\n', length(coord_diff));
    % 计算平移矢量 (Offset)
    offset = mean(data_int(coord_diff, 5:7) - data_amb(coord_diff, 5:7));
    fprintf('检测到可能的平移量 (X Y Z Offset): %.4f %.4f %.4f\n', offset);
end
