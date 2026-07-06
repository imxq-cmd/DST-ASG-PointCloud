#include <pcl/octree/octree_pointcloud_voxelcentroid.h>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/console/time.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <omp.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <memory>
#include <algorithm>
#include <pcl/search/kdtree.h>
#include <vector>
#include <algorithm>
#include <iostream>
#include <cmath>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/crop_box.h>
#include <pcl/common/common.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/console/time.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/random_sample.h>
#include <pcl/keypoints/uniform_sampling.h>//均匀采样
#include <pcl/common/distances.h>
#include <pcl/features/normal_3d.h>
using namespace std;
template<typename T>
T clamp(const T& value, const T& low, const T& high) {
	return (value < low) ? low : ((value > high) ? high : value);
}
// 评估指标计算函数
double computeRMSE(const pcl::PointCloud<pcl::PointXYZ>::Ptr& original,
	const pcl::PointCloud<pcl::PointXYZ>::Ptr& downsampled) {
	if (downsampled->empty()) return 0.0;

	pcl::search::KdTree<pcl::PointXYZ> kdtree;
	kdtree.setInputCloud(downsampled);

	double mse = 0.0;
#pragma omp parallel for reduction(+:mse)
	for (size_t i = 0; i < original->size(); ++i) {
		const auto& point = original->points[i];
		std::vector<int> indices(1);
		std::vector<float> sqr_distances(1);
		if (kdtree.nearestKSearch(point, 1, indices, sqr_distances) > 0) {
			mse += sqr_distances[0];
		}
	}
	mse /= original->size();
	return std::sqrt(mse);
}

double computeMaxError(const pcl::PointCloud<pcl::PointXYZ>::Ptr& original,
	const pcl::PointCloud<pcl::PointXYZ>::Ptr& downsampled) {
	if (downsampled->empty()) return 0.0;

	pcl::search::KdTree<pcl::PointXYZ> kdtree;
	kdtree.setInputCloud(downsampled);

	double max_error = 0.0;
#pragma omp parallel 
	{
		double local_max = 0.0;
#pragma omp for nowait
		for (size_t i = 0; i < original->size(); ++i) {
			const auto& point = original->points[i];
			std::vector<int> indices(1);
			std::vector<float> sqr_distances(1);
			if (kdtree.nearestKSearch(point, 1, indices, sqr_distances) > 0) {
				double dist = std::sqrt(sqr_distances[0]);
				if (dist > local_max) local_max = dist;
			}
		}
#pragma omp critical
		{
			if (local_max > max_error) max_error = local_max;
		}
	}
	return max_error;
}

double computeHausdorffDistance(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud1,
	const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud2) {
	if (cloud1->empty() || cloud2->empty()) return 0.0;

	pcl::search::KdTree<pcl::PointXYZ> tree1, tree2;
	tree1.setInputCloud(cloud1);
	tree2.setInputCloud(cloud2);

	double max1 = 0.0, max2 = 0.0;

	// Cloud1 to Cloud2
#pragma omp parallel for reduction(max:max1)
	for (size_t i = 0; i < cloud1->size(); ++i) {
		std::vector<int> indices(1);
		std::vector<float> sqr_distances(1);
		if (tree2.nearestKSearch(cloud1->points[i], 1, indices, sqr_distances) > 0) {
			double dist = std::sqrt(sqr_distances[0]);
			if (dist > max1) max1 = dist;
		}
	}

	// Cloud2 to Cloud1
#pragma omp parallel for reduction(max:max2)
	for (size_t i = 0; i < cloud2->size(); ++i) {
		std::vector<int> indices(1);
		std::vector<float> sqr_distances(1);
		if (tree1.nearestKSearch(cloud2->points[i], 1, indices, sqr_distances) > 0) {
			double dist = std::sqrt(sqr_distances[0]);
			if (dist > max2) max2 = dist;
		}
	}

	return std::max(max1, max2);
}
void visualizeComparison(const pcl::PointCloud<pcl::PointXYZ>::Ptr& original,
	const pcl::PointCloud<pcl::PointXYZ>::Ptr& filtered) {
	pcl::visualization::PCLVisualizer::Ptr viewer(new pcl::visualization::PCLVisualizer("降采样对比"));
	viewer->initCameraParameters();

	int vp0 = 0, vp1 = 1;

	// 左视口：原始点云（红色）
	viewer->createViewPort(0.0, 0.0, 0.5, 1.0, vp0);
	if (!original->empty()) {
		viewer->addPointCloud<pcl::PointXYZ>(original, "original_cloud", vp0);
		viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_COLOR, 1.0, 0.0, 0.0, "original_cloud");
	}

	// 右视口：降采样点云（绿色）
	viewer->createViewPort(0.5, 0.0, 1.0, 1.0, vp1);
	if (!filtered->empty()) {
		viewer->addPointCloud<pcl::PointXYZ>(filtered, "filtered_cloud", vp1);
		viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_COLOR, 0.0, 1.0, 0.0, "filtered_cloud");
	}

	// 通用设置
	viewer->setBackgroundColor(0.3, 0.3, 0.3);
	viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "original_cloud");
	viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "filtered_cloud");
	viewer->addText("Original Cloud", 10, 20, 15, 1.0, 1.0, 1.0, "original_text", vp0);
	viewer->addText("Filtered Cloud", 10, 20, 15, 1.0, 1.0, 1.0, "filtered_text", vp1);

	while (!viewer->wasStopped()) {
		viewer->spinOnce(100);
	}
}
void farthestsample(pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud, pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud_filtered, int num_pts)
{
	size_t N = cloud->size();
	assert(N >= num_pts);

	srand(time(0));
	size_t seed_index = rand() % N;
	pcl::PointXYZ p = cloud->points[seed_index];;
	cloud_filtered->push_back(p);
	cloud->erase(cloud->begin() + seed_index);

	for (size_t i = 1; i < num_pts; i++)
	{
		float max_distance = 0;
		size_t max_index = 0;

		for (size_t j = 0; j < cloud->size(); j++)
		{
			float distance = pcl::euclideanDistance(p, cloud->points[j]);
			if (distance > max_distance)
			{
				max_distance = distance;
				max_index = max_index;
			}
		}
		p = cloud->points[max_index];
		cloud_filtered->push_back(p);
		cloud->erase(cloud->begin() + max_index);
	}
}

void normalspacesample(pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud, pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud_filtered, int k, float sample_ratio)
{
	pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);   //创建用于最近邻搜索的KD-Tree
	pcl::PointCloud<pcl::Normal>::Ptr cloud_normals(new pcl::PointCloud<pcl::Normal>);		//存储输出数据
	pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> normalEstimation;						//创建法线估计向量
	normalEstimation.setInputCloud(cloud);													//输入点云
	normalEstimation.setKSearch(k);															//使用当前点周围最近的个数
	normalEstimation.compute(*cloud_normals);												//计算法线

	//通过concatenateFields函数将point和normal组合起来形成PointNormal点云数据
	pcl::PointCloud<pcl::PointNormal>::Ptr cloud_with_normal(new pcl::PointCloud<pcl::PointNormal>);
	pcl::concatenateFields(*cloud, *cloud_normals, *cloud_with_normal);

	std::sort(cloud_with_normal->begin(), cloud_with_normal->end(), [](pcl::PointNormal pt1, pcl::PointNormal pt2) {return pt1.curvature > pt2.curvature; });
	for (size_t i = 0; i < sample_ratio*cloud->size(); i++)
	{
		cloud_filtered->push_back(pcl::PointXYZ(cloud_with_normal->points[i].x, cloud_with_normal->points[i].y, cloud_with_normal->points[i].z));
	}
}
int main(int argc, char** argv) {
	// 初始化计时器
	pcl::console::TicToc timer;
	timer.tic();
	// 加载点云
	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	if (pcl::io::loadPCDFile("rabbit.pcd", *cloud) == -1 || cloud->empty()) {
		std::cerr << "无法加载点云文件或文件为空！" << std::endl;
		return -1;
	}
	std::cout << "原始点云数量: " << cloud->size() << std::endl;
	
	// 保留原始点云副本
	pcl::PointCloud<pcl::PointXYZ>::Ptr original_cloud(new pcl::PointCloud<pcl::PointXYZ>(*cloud));

	// 执行采样
	pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZ>);
/*	farthestsample(cloud, filtered_cloud, 17973);

	// 使用原始点云计算采样率
	float sampling_rate = static_cast<float>(filtered_cloud->size()) / original_cloud->size();
*/	std::cerr << "原始点云数据点数: " << cloud->size() << std::endl;
	//降采样开始
	//pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZ>);
	normalspacesample(cloud, filtered_cloud, 10, 0.5f);
	
/*	farthestsample(cloud, filtered_cloud, 17973);
	
	
	//均匀
	pcl::UniformSampling<pcl::PointXYZ> US;//创建均匀采样滤波对象
	US.setInputCloud(cloud);//设置输入点云
	US.setRadiusSearch(0.001853f);//设置滤波时创建球体的半径
	US.filter(*filtered_cloud);//执行滤波并将结果保存在cloud_filtered中
	
	//随机
	pcl::RandomSample<pcl::PointXYZ> random_sampling;
	random_sampling.setInputCloud(cloud);
	random_sampling.setSample(17973);  // 设置希望得到的点数
	random_sampling.filter(*filtered_cloud);
	
	
	
	//体素
	pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZ>);
	float leftSize = 0.001022f;
	// Create the filtering object
	pcl::VoxelGrid<pcl::PointXYZ> sor;
	sor.setInputCloud(cloud);
	sor.setLeafSize(leftSize, leftSize, leftSize);
	sor.filter(*filtered_cloud);

	
// 空间边界计算
	pcl::PointXYZ min_pt, max_pt;
	pcl::getMinMax3D(*cloud, min_pt, max_pt);

	// 参数配置
	const float initial_block_size = 0.005f;     // 初始分块尺寸（X/Y平面）
	const int target_points_per_voxel = 10000;    // 目标体素密度
	const float max_voxel_size = 0.00214f;      // 最大体素尺寸
	const float min_voxel_size = 0.001f;         // 最小体素尺寸
	const float z_total = max_pt.z - min_pt.z;   // Z轴总高度

	// 构建Octree加速查询
	pcl::octree::OctreePointCloudSearch<pcl::PointXYZ> octree(initial_block_size);
	octree.setInputCloud(cloud);
	octree.addPointsFromInputCloud();

	// 预计算参数
	const float initial_block_volume = initial_block_size * initial_block_size * z_total;

	// 多线程处理
	vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> thread_clouds(omp_get_max_threads());
	// 初始化计时器
	pcl::console::TicToc timer;
	timer.tic();
#pragma omp parallel
	{
		const int tid = omp_get_thread_num();
		thread_clouds[tid].reset(new pcl::PointCloud<pcl::PointXYZ>());
		thread_clouds[tid]->reserve(cloud->size() / (10 * omp_get_num_threads()));

#pragma omp for schedule(dynamic, 4) collapse(2)
		for (float x = min_pt.x; x < max_pt.x; x += initial_block_size) {
			for (float y = min_pt.y; y < max_pt.y; y += initial_block_size) {
				// 三维搜索区域定义
				Eigen::Vector3f min_box(x, y, min_pt.z);
				Eigen::Vector3f max_box(x + initial_block_size,
					y + initial_block_size,
					max_pt.z);

				// Octree快速区域查询
				vector<int> indices;
				octree.boxSearch(min_box, max_box, indices);
				if (indices.empty()) continue;

				// 密度自适应计算
				const float density = indices.size() / initial_block_volume;
				const float voxel_size = clamp(
					pow(target_points_per_voxel / (density + 1e-6f), 1.0f / 3.0f),  // 修正pow参数
					min_voxel_size,
					max_voxel_size
				);

				// 体素滤波
				pcl::VoxelGrid<pcl::PointXYZ> voxel_filter;
				voxel_filter.setLeafSize(voxel_size, voxel_size, voxel_size);

				pcl::PointCloud<pcl::PointXYZ>::Ptr block_cloud(new pcl::PointCloud<pcl::PointXYZ>);
				pcl::copyPointCloud(*cloud, indices, *block_cloud);

				pcl::PointCloud<pcl::PointXYZ> downsampled;
				voxel_filter.setInputCloud(block_cloud);
				voxel_filter.filter(downsampled);

				// 线程本地存储
				*(thread_clouds[tid]) += downsampled;
			}
		}
	}

	// 合并线程结果
	pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZ>);
	for (const auto& cloud : thread_clouds) {
		if (cloud && !cloud->empty()) {
			*filtered_cloud += *cloud;
		}
	}
    cout << "滤波耗时: " << timer.toc() / 1000 << "s" << endl;
	*/

	// 计算评估指标
	double rmse = computeRMSE(cloud, filtered_cloud);
	double max_error = computeMaxError(cloud, filtered_cloud);
	double hausdorff = computeHausdorffDistance(cloud, filtered_cloud);
	float sampling_rate = static_cast<float>(filtered_cloud->size()) / cloud->size();

	// 输出结果
	std::cout << "\n===== 评估结果 =====\n"
		<< "采样率: " << sampling_rate * 100 << "%\n"
		<< "均方根误差: " << rmse << " m\n"
		<< "最大误差: " << max_error << " m\n"
		<< "Hausdorff距离: " << hausdorff << " m\n"<< std::endl;
	std::cerr << "滤波后点云数据点数: " << filtered_cloud->size() << std::endl;
	cout << "滤波耗时: " << timer.toc() / 1000 << "s" << endl;
	// 可视化
	visualizeComparison(original_cloud, filtered_cloud);

	return 0;
}