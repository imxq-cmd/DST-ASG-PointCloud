#include <iostream>
#include <cmath>
#include <algorithm>  // 添加algorithm头文件用于std::clamp
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/crop_box.h>
#include <pcl/common/common.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/console/time.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/octree/octree.h>

template<typename T>
T clamp(const T& value, const T& low, const T& high) {
	return (value < low) ? low : ((value > high) ? high : value);
}

using namespace std;
void visualizeComparison(const pcl::PointCloud<pcl::PointXYZ>::Ptr& original,
	const pcl::PointCloud<pcl::PointXYZ>::Ptr& filtered) {
	// 创建可视化对象
	pcl::visualization::PCLVisualizer::Ptr viewer(new pcl::visualization::PCLVisualizer("降采样对比"));
	viewer->initCameraParameters();

	// 创建左右两个视口
	int v1 = 0;
	int v2 = 1;
	viewer->createViewPort(0.0, 0.0, 0.5, 1.0, v1);  // 左视口
	viewer->createViewPort(0.5, 0.0, 1.0, 1.0, v2);  // 右视口

	// 添加原始点云到左视口（红色）
	pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> red(original, 255, 0, 0);
	viewer->addPointCloud<pcl::PointXYZ>(original, red, "original_cloud", v1);

	// 添加滤波后点云到右视口（绿色）
	pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> green(filtered, 0, 255, 0);
	viewer->addPointCloud<pcl::PointXYZ>(filtered, green, "filtered_cloud", v2);

	// 设置显示属性
	viewer->setBackgroundColor(0.3, 0.3, 0.3);  // 背景灰色
	viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 1, "original_cloud");
	viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 1, "filtered_cloud");

	// 添加文字说明
	viewer->addText("Original Cloud", 10, 20, "v1_text", v1);
	viewer->addText("Filtered Cloud", 10, 20, "v2_text", v2);

	// 主循环
	while (!viewer->wasStopped()) {
		viewer->spinOnce(100);
	}
}

int main(int argc, char** argv)
{
	// 读取原始点云
	pcl::PCLPointCloud2::Ptr cloud_pc2(new pcl::PCLPointCloud2);
	pcl::PCDReader reader;
	reader.read("rabbit.pcd", *cloud_pc2);

	// 转换为PointXYZ格式
	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_xyz(new pcl::PointCloud<pcl::PointXYZ>);
	pcl::fromPCLPointCloud2(*cloud_pc2, *cloud_xyz);
	pcl::console::TicToc timer;
	timer.tic();
	std::cerr << "原始点云数据点数: " << cloud_xyz->size() << std::endl;

	// 获取点云空间边界
	pcl::PointXYZ min_pt, max_pt;
	pcl::getMinMax3D(*cloud_xyz, min_pt, max_pt);

	// 修正参数配置
	const float initial_block_size = 0.005f;
	const int target_points_per_voxel = 1000;
	const float max_voxel_size = 0.002344f;
	const float min_voxel_size = 0.001f;

	// 创建输出点云
	pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZ>);
	filtered_cloud->reserve(cloud_xyz->size() / 10);

	// 并行化空间分块处理
#pragma omp parallel for collapse(2) schedule(dynamic)
	for (float x = min_pt.x; x < max_pt.x; x += initial_block_size) {
		for (float y = min_pt.y; y < max_pt.y; y += initial_block_size) {
			pcl::PointCloud<pcl::PointXYZ>::Ptr local_cloud(new pcl::PointCloud<pcl::PointXYZ>);

			for (float z = min_pt.z; z < max_pt.z; z += initial_block_size) {
				// 使用CropBox进行区域搜索
				pcl::CropBox<pcl::PointXYZ> cropBox;
				cropBox.setInputCloud(cloud_xyz);
				Eigen::Vector4f min_pt_box(x, y, z, 1.0f);
				Eigen::Vector4f max_pt_box(x + initial_block_size,
					y + initial_block_size,
					z + initial_block_size,
					1.0f);
				cropBox.setMin(min_pt_box);
				cropBox.setMax(max_pt_box);

				std::vector<int> indices;
				cropBox.filter(indices);

				if (indices.empty()) continue;

				// 计算自适应体素尺寸
				const float density = indices.size() / pow(initial_block_size, 3);
				float voxel_size = clamp(
					pow(target_points_per_voxel / (density + 1e-6f), 1.0f / 3),
					min_voxel_size,
					max_voxel_size
				);

				// 体素滤波
				pcl::VoxelGrid<pcl::PointXYZ> voxel_filter;
				voxel_filter.setLeafSize(voxel_size, voxel_size, voxel_size);
				pcl::PointCloud<pcl::PointXYZ>::Ptr block_cloud(new pcl::PointCloud<pcl::PointXYZ>);
				for (const auto& idx : indices) {
					block_cloud->push_back(cloud_xyz->points[idx]);
				}

				pcl::PointCloud<pcl::PointXYZ>::Ptr downsampled_block(new pcl::PointCloud<pcl::PointXYZ>);
				voxel_filter.setInputCloud(block_cloud);
				voxel_filter.filter(*downsampled_block);

				// 合并结果
				*local_cloud += *downsampled_block;
			}

#pragma omp critical
			{
				*filtered_cloud += *local_cloud;
			}
		}
	}

	std::cerr << "滤波后点云数据点数: " << filtered_cloud->size() << std::endl;
	cout << "滤波耗时: " << timer.toc() / 1000 << "s" << endl;

	// 保存结果
	//pcl::PCLPointCloud2 output_pc2;
	//pcl::toPCLPointCloud2(*filtered_cloud, output_pc2);
	//pcl::PCDWriter writer;
	//writer.write("adaptive_downsampled.pcd", output_pc2);

	// 新增可视化对比
	visualizeComparison(cloud_xyz, filtered_cloud);


	return 0;
}