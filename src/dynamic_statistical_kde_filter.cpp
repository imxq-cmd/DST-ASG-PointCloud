#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/visualization/cloud_viewer.h>
#include <cmath>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/radius_outlier_removal.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <random>
#include <chrono>
#include <vector>
#include <pcl/surface/mls.h>
#include <pcl/console/time.h>
using namespace std::chrono;
using namespace std;

typedef pcl::PointXYZ PointT;

// 计算平均邻域距离用于自动设置sigma参数
double computeAverageDistance(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, int K) {
	pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
	kdtree.setInputCloud(cloud);
	double total_distance = 0.0;
	int total_points = 0;

	for (size_t i = 0; i < cloud->size(); ++i) {
		std::vector<int> indices(K + 1);
		std::vector<float> distances(K + 1);

		if (kdtree.nearestKSearch(cloud->points[i], K + 1, indices, distances) > 0) {
			for (size_t j = 1; j < indices.size(); ++j) {
				total_distance += std::sqrt(distances[j]);
				total_points++;
			}
		}
	}
	return total_distance / total_points;
}

// 改进的统计滤波函数
pcl::PointCloud<pcl::PointXYZ>::Ptr improvedStatisticalFilter(
	const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
	int k, double stddev_mult, double omega)
{
	pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
	kdtree.setInputCloud(cloud);

	vector<float> avg_distances;
	for (size_t i = 0; i < cloud->size(); ++i) {
		vector<int> indices(k + 1);
		vector<float> distances;
		if (kdtree.nearestKSearch(cloud->points[i], k + 1, indices, distances) > 0) {
			float avg = 0.0;
			for (size_t j = 1; j < distances.size(); ++j)
				avg += sqrt(distances[j]);
			avg_distances.push_back(avg / k);
		}
		else {
			avg_distances.push_back(0);
		}
	}

	// 计算均值和标准差
	double mean = 0, stddev = 0;
	for (auto& d : avg_distances) mean += d;
	mean /= avg_distances.size();

	for (auto& d : avg_distances)
		stddev += pow(d - mean, 2);
	stddev = sqrt(stddev / avg_distances.size());

	// 计算动态阈值 
	double threshold = omega * (mean + stddev_mult * stddev);

	// 过滤点云
	pcl::PointCloud<pcl::PointXYZ>::Ptr filtered(new pcl::PointCloud<pcl::PointXYZ>);
	for (size_t i = 0; i < cloud->size(); ++i) {
		if (avg_distances[i] <= threshold)
			filtered->push_back(cloud->points[i]);
	}
	filtered->width = filtered->size();
	filtered->height = 1;
	return filtered;
}

// 高斯噪声生成函数
void addGaussianNoise(pcl::PointCloud<PointT>::Ptr cloud, int num_points, float mean, float stddev) {
	std::default_random_engine generator;
	std::normal_distribution<float> dist_x(mean, stddev);
	std::normal_distribution<float> dist_y(mean, stddev);
	std::normal_distribution<float> dist_z(mean, stddev);

	pcl::PointCloud<PointT>::Ptr noise(new pcl::PointCloud<PointT>);
	noise->resize(num_points);

	for (auto& point : *noise) {
		point.x = dist_x(generator);
		point.y = dist_y(generator);
		point.z = dist_z(generator);
	}
	*cloud += *noise;
}

int main(int argc, char** argv) {
	// 读取点云数据
	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	if (pcl::io::loadPCDFile<pcl::PointXYZ>("fangjian.pcd", *cloud) == -1) {
		PCL_ERROR("Could not read file 000000.pcd \n");
		return -1;
	}
	cout << "原始数量: " << cloud->size() << endl;
	// 算法参数设置
	const int K = 20;            // 近邻点数量（不包括自身）噪点k=20，xi=220
	const double xi = 8.0;       // 密度阈值（需要根据数据调整）房间：k=20，xi=8.0
	double sigma = 0.1;          // 高斯核带宽（初始值）

	int noise_points = 0;       // 噪声点数量
	float noise_mean = 0.0f;       // 噪声均值
	float noise_stddev = 0.1f;     // 噪声标准差

	// 添加高斯噪声
	auto start = high_resolution_clock::now();
	addGaussianNoise(cloud, noise_points, noise_mean, noise_stddev);
	cout << "原始噪声数量: " << cloud->size() << endl;
	const int K_STAT = 50;          // 统计滤波近邻数
	const double STDDEV_MULT = 0.5;  // 标准差乘数fangjian：0.5，去噪：0.1；
	const double OMEGA = 1.2;        // 距离阈值比例因子

	//计时
	pcl::console::TicToc timer1;
	timer1.tic();
	// 第一步：改进统计滤波
	auto filtered_stat = improvedStatisticalFilter(cloud, K_STAT, STDDEV_MULT, OMEGA);
	cout << "统计滤波耗时: " << timer1.toc() / 1000 << "s" << endl;
	cout << "统计数量: " << filtered_stat->size() << endl;
	// 自动计算sigma（基于平均邻域距离）
	sigma = computeAverageDistance(filtered_stat, K);
	std::cout << "Auto calculated sigma: " << sigma << std::endl;
	//计时
	pcl::console::TicToc timer;
	timer.tic();
	// 建立KD树索引（使用filtered_stat）
	pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
	kdtree.setInputCloud(filtered_stat);

	// 创建去噪后的点云
	pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZ>);

	// 修正后的核密度滤波循环
	for (size_t i = 0; i < filtered_stat->size(); ++i) {
		std::vector<int> indices(K + 1);
		std::vector<float> distances(K + 1);
		double density = 0.0;

		if (kdtree.nearestKSearch(filtered_stat->points[i], K + 1, indices, distances) > 0) {
			// 跳过第一个点（自身）
			for (size_t j = 1; j < indices.size(); ++j) {
				float d = std::sqrt(distances[j]);
				density += std::exp(-(d*d) / (2 * sigma*sigma));
			}
		}

		// 动态调整阈值（新增）
		double adaptive_xi = xi * (1.0 - std::exp(-sigma / 0.1));
		if (density >= adaptive_xi) {
			filtered_cloud->push_back(filtered_stat->points[i]);
		}
	}

	// 结果验证
	if (filtered_cloud->size() > filtered_stat->size()) {
		std::cerr << "Error: Denoised cloud larger than input!" << std::endl;
		return -1;
	}
	cout << "去噪数量: " << filtered_cloud->size() << std::endl;
	cout << "密度滤波耗时: " << timer.toc() / 1000 << "s" << endl;
	// MLS平滑
	//Set up the KDTree
	//pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
	//tree->setInputCloud(cloud);
	//最小二乘法(MLS)点云平滑参数设置
	//pcl::PointCloud<pcl::PointXYZ>::Ptr mls_points(new pcl::PointCloud<pcl::PointXYZ>);
	//pcl::MovingLeastSquares<pcl::PointXYZ, pcl::PointXYZ> mls;
	//mls.setInputCloud(filtered_cloud);
	//mls.setPolynomialOrder(2);
	//mls.setSearchMethod(tree);
	//mls.setSearchRadius(10);
	//mls.process(*mls_points);
	// 保存去噪结果
	//pcl::io::savePCDFileASCII("filtered_000000.pcd", *filtered_cloud);
	//cout << "平滑数量: " << mls_points->size() << std::endl;

	// 可视化结果
	// 修改后的可视化部分
	pcl::visualization::PCLVisualizer::Ptr viewer(new pcl::visualization::PCLVisualizer("点云去噪对比"));

	// 设置左右两个视口（左侧0-0.5，右侧0.5-1）
	int v1(0), v2(0);
	viewer->createViewPort(0.0, 0.0, 0.5, 1.0, v1);  // 左视口
	viewer->createViewPort(0.5, 0.0, 1.0, 1.0, v2);  // 右视口

	// 设置背景颜色
	viewer->setBackgroundColor(0.2, 0.2, 0.2, v1);
	viewer->setBackgroundColor(0.3, 0.3, 0.3, v2);

	// 添加带噪声的原始点云（左视口）
	pcl::visualization::PointCloudColorHandlerCustom<PointT> noisy_color(cloud, 255, 0, 0); // 红色
	viewer->addPointCloud<PointT>(cloud, noisy_color, "noisy_cloud", v1);

	// 添加去噪后的点云（右视口）
	pcl::visualization::PointCloudColorHandlerCustom<PointT> filtered_color(filtered_cloud, 0, 255, 0); // 绿色
	viewer->addPointCloud<PointT>(filtered_cloud, filtered_color, "filtered_cloud", v2);

	// 添加文字标注
	viewer->addText("Noisy Point Cloud", 10, 20, "v1_text", v1);
	viewer->addText("Filtered Point Cloud", 10, 20, "v2_text", v2);

	// 设置点云渲染属性
	viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "noisy_cloud");
	viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "filtered_cloud");


	// 保持窗口交互
	while (!viewer->wasStopped()) {
		viewer->spinOnce(100);
	}

	return 0;
}