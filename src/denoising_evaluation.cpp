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
#include <pcl/features/normal_3d.h>
#include <pcl/surface/poisson.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/filters/sampling_surface_normal.h>
#include <boost/thread/thread.hpp>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/filters/normal_space.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <omp.h>  // ����OpenMP֧��
using namespace std::chrono;
using namespace std;
// SIMDָ��ͷ�ļ�
#ifdef __SSE__
#include <xmmintrin.h>
#endif

#include <pcl/filters/median_filter.h>
typedef pcl::PointXYZ PointT;
typedef pcl::PointXYZ PointType;
typedef pcl::PointNormal PointNormalType;
typedef pcl::Normal NormalType;

class keypoints {
public:
	pcl::PointCloud<PointType>				cloud1, cloud2;
	pcl::PointCloud<NormalType>				cloud1_normals, cloud2_normals;
	pcl::PointCloud<PointNormalType>		cloud1_point_normals, cloud2_point_normals;
	pcl::PointCloud<PointType>				cloud1_keypoints, cloud2_keypoints;

	template <typename T>
	void calculate_normals(float radius, T cloud1, T cloud2)
	{
		// Estimate the normals.
		pcl::NormalEstimationOMP<pcl::PointXYZ, pcl::Normal> normalEstimation;
		normalEstimation.setRadiusSearch(radius);
		normalEstimation.setNumberOfThreads(12);
		pcl::search::KdTree<pcl::PointXYZ>::Ptr kdtree(new pcl::search::KdTree<pcl::PointXYZ>);
		normalEstimation.setSearchMethod(kdtree);

		normalEstimation.setInputCloud(cloud1.makeShared());
		normalEstimation.compute(cloud1_normals);
	}

	void compute_sampling_surface_normal_keypoints()
	{
		pcl::PointCloud<PointNormalType> Temp_cloud1_point_normals;
		pcl::concatenateFields(cloud1, cloud1_normals, cloud1_point_normals);//SamplingSurfaceNormal�����ĵ�����Ҫ������Ϣ ���ӷ���

		pcl::SamplingSurfaceNormal<PointNormalType> ssn;

		ssn.setInputCloud(cloud1_point_normals.makeShared());
		ssn.setSeed(1);
		ssn.setSample(2);
		ssn.setRatio(0.1);//ÿ�������в����ı��� ����Խ���Խ��
		ssn.filter(Temp_cloud1_point_normals);

		cloud1_keypoints.resize(Temp_cloud1_point_normals.size());
		for (size_t i = 0; i < Temp_cloud1_point_normals.size(); i++)//��ʾ�ؼ����XYZ����
		{
			cloud1_keypoints.points[i].x = Temp_cloud1_point_normals.points[i].x;
			cloud1_keypoints.points[i].y = Temp_cloud1_point_normals.points[i].y;
			cloud1_keypoints.points[i].z = Temp_cloud1_point_normals.points[i].z;
		}
	}
};
// Ԥ���㳣���Ż�
constexpr float SQRT2PI = 2.5066282746310002f;  // sqrt(2*pi)

// SIMD�Ż���ָ����������
#ifdef __SSE__
inline __m128 fast_exp(__m128 x) {
	x = _mm_add_ps(_mm_mul_ps(x, _mm_set1_ps(1.4426950408889634f)), _mm_set1_ps(3.0f));
	__m128i i = _mm_cvtps_epi32(x);
	x = _mm_sub_ps(x, _mm_cvtepi32_ps(i));
	__m128 xx = _mm_mul_ps(x, x);
	__m128 v = _mm_add_ps(_mm_mul_ps(xx, _mm_set1_ps(0.4997051459056874f)),
		_mm_add_ps(_mm_mul_ps(x, _mm_set1_ps(0.9997665558437224f)),
			_mm_set1_ps(0.6955568567117315f)));
	return _mm_castsi128_ps(_mm_add_epi32(_mm_castps_si128(v), _mm_slli_epi32(i, 23)));
}
#endif

double computeAverageDistance(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, int K) {
	pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
	kdtree.setInputCloud(cloud);
	kdtree.setEpsilon(0.1f);

	double total_distance = 0.0;
	size_t total_points = 0;
	const size_t cloud_size = cloud->size();

#pragma omp parallel reduction(+:total_distance, total_points)
	{
		vector<int> indices(K + 1);
		vector<float> distances(K + 1);

#pragma omp for schedule(dynamic, 1000)
		for (int i = 0; i < static_cast<int>(cloud_size); ++i) {
			if (kdtree.nearestKSearch(cloud->points[i], K + 1, indices, distances) > 0) {
				for (size_t j = 1; j < distances.size(); ++j) {
					total_distance += sqrtf(distances[j]);
					total_points++;
				}
			}
		}
	}
	return total_distance / max(total_points, static_cast<size_t>(1));
}

pcl::PointCloud<pcl::PointXYZ>::Ptr improvedStatisticalFilter(
	const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
	int k, double stddev_mult, double omega)
{
	pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
	kdtree.setInputCloud(cloud);
	kdtree.setEpsilon(0.1f);

	const size_t cloud_size = cloud->size();
	vector<float> avg_distances(cloud_size);

#pragma omp parallel
	{
		vector<int> indices(k + 1);
		vector<float> distances(k + 1);

#pragma omp for schedule(dynamic, 1000)
		for (int i = 0; i < static_cast<int>(cloud_size); ++i) {
			if (kdtree.nearestKSearch(cloud->points[i], k + 1, indices, distances) > 0) {
				float avg = 0.0f;
				for (size_t j = 1; j < distances.size(); ++j) {
					avg += sqrtf(distances[j]);
				}
				avg_distances[i] = avg / k;
			}
		}
	}

	double mean = 0.0;
#pragma omp parallel for reduction(+:mean)
	for (int i = 0; i < cloud_size; ++i) {
		mean += avg_distances[i];
	}
	mean /= cloud_size;

	double stddev = 0.0;
#pragma omp parallel for reduction(+:stddev)
	for (int i = 0; i < cloud_size; ++i) {
		stddev += pow(avg_distances[i] - mean, 2);
	}
	stddev = sqrt(stddev / cloud_size);

	const float threshold = omega * (mean + stddev_mult * stddev);

	pcl::PointCloud<pcl::PointXYZ>::Ptr filtered(new pcl::PointCloud<pcl::PointXYZ>);
	filtered->reserve(cloud_size * 0.9);

#pragma omp parallel
	{
		pcl::PointCloud<pcl::PointXYZ>::Ptr local(new pcl::PointCloud<pcl::PointXYZ>);
		local->reserve(cloud_size / omp_get_num_threads());

#pragma omp for nowait
		for (int i = 0; i < cloud_size; ++i) {
			if (avg_distances[i] <= threshold) {
				local->push_back(cloud->points[i]);
			}
		}

#pragma omp critical
		{
			*filtered += *local;
		}
	}

	filtered->width = filtered->size();
	filtered->height = 1;
	return filtered;
}

// ��˹�������ɺ���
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
// ����Chamfer Distance
double computeCD(pcl::PointCloud<PointT>::Ptr cloud1, pcl::PointCloud<PointT>::Ptr cloud2) {
	pcl::KdTreeFLANN<PointT> kdtree1, kdtree2;
	kdtree1.setInputCloud(cloud1);
	kdtree2.setInputCloud(cloud2);

	double sum1 = 0.0;
	for (const auto& point : cloud2->points) {
		std::vector<int> ind(1);
		std::vector<float> dist(1);
		if (kdtree1.nearestKSearch(point, 1, ind, dist) > 0) {
			sum1 += dist[0]; // ʹ��ƽ������
		}
	}
	sum1 /= cloud2->size();

	double sum2 = 0.0;
	for (const auto& point : cloud1->points) {
		std::vector<int> ind(1);
		std::vector<float> dist(1);
		if (kdtree2.nearestKSearch(point, 1, ind, dist) > 0) {
			sum2 += dist[0];
		}
	}
	sum2 /= cloud1->size();

	return (sum1 + sum2) / 2.0;
}

// ����Hausdorff Distance
double computeHD(pcl::PointCloud<PointT>::Ptr cloud1, pcl::PointCloud<PointT>::Ptr cloud2) {
	pcl::KdTreeFLANN<PointT> kdtree1, kdtree2;
	kdtree1.setInputCloud(cloud1);
	kdtree2.setInputCloud(cloud2);

	double max_dist1 = 0.0;
	for (const auto& point : cloud2->points) {
		std::vector<int> ind(1);
		std::vector<float> dist(1);
		if (kdtree1.nearestKSearch(point, 1, ind, dist) > 0) {
			if (dist[0] > max_dist1) {
				max_dist1 = dist[0];
			}
		}
	}
	max_dist1 = sqrt(max_dist1);

	double max_dist2 = 0.0;
	for (const auto& point : cloud1->points) {
		std::vector<int> ind(1);
		std::vector<float> dist(1);
		if (kdtree2.nearestKSearch(point, 1, ind, dist) > 0) {
			if (dist[0] > max_dist2) {
				max_dist2 = dist[0];
			}
		}
	}
	max_dist2 = sqrt(max_dist2);

	return std::max(max_dist1, max_dist2);
}

// ����������������
pcl::PolygonMesh::Ptr generateMesh(pcl::PointCloud<PointT>::Ptr cloud) {
	// ���߹���
	pcl::NormalEstimation<PointT, pcl::Normal> ne;
	ne.setInputCloud(cloud);
	pcl::search::KdTree<PointT>::Ptr tree(new pcl::search::KdTree<PointT>());
	ne.setSearchMethod(tree);
	pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
	ne.setRadiusSearch(0.03);  // ���ݵ����ܶȵ���
	ne.compute(*normals);

	// ƴ�ӵ��ƺͷ���
	pcl::PointCloud<pcl::PointNormal>::Ptr cloud_with_normals(new pcl::PointCloud<pcl::PointNormal>);
	pcl::concatenateFields(*cloud, *normals, *cloud_with_normals);

	// �����ؽ�
	pcl::Poisson<pcl::PointNormal> poisson;
	poisson.setDepth(8);       // �ؽ����
	poisson.setInputCloud(cloud_with_normals);
	pcl::PolygonMesh::Ptr mesh(new pcl::PolygonMesh);
	poisson.reconstruct(*mesh);

	return mesh;
}
// ����Point-to-Mesh (�����Ϊ�㵽�ο����Ƶ�ƽ��ƽ������)
// �Ľ���P2M���㣨�㵽������ʵ���룩
double computeP2M(pcl::PointCloud<PointT>::Ptr cloud, pcl::PolygonMesh::Ptr mesh) {
	// ת����������
	pcl::PointCloud<PointT>::Ptr mesh_cloud(new pcl::PointCloud<PointT>);
	pcl::fromPCLPointCloud2(mesh->cloud, *mesh_cloud);

	// ����KD�����ڿ�������
	pcl::KdTreeFLANN<PointT> kdtree;
	kdtree.setInputCloud(mesh_cloud);

	double total_distance = 0.0;
	const auto& polygons = mesh->polygons;

#pragma omp parallel for reduction(+:total_distance)
	for (size_t i = 0; i < cloud->size(); ++i) {
		const PointT& pt = cloud->points[i];

		// ����1���ҵ������
		std::vector<int> indices(1);
		std::vector<float> dists(1);
		kdtree.nearestKSearch(pt, 1, indices, dists);

		// ����2����������������
		double min_dist = std::numeric_limits<double>::max();
		const PointT& nearest_mesh_pt = mesh_cloud->points[indices[0]];

		// �������������Σ�ʵ��Ӧ�Ż�Ϊ���������Σ�
		for (const auto& polygon : polygons) {
			if (polygon.vertices.size() != 3) continue;

			// ��ȡ�����ζ���
			const PointT& v0 = mesh_cloud->points[polygon.vertices[0]];
			const PointT& v1 = mesh_cloud->points[polygon.vertices[1]];
			const PointT& v2 = mesh_cloud->points[polygon.vertices[2]];

			// ����㵽�����ξ���
			Eigen::Vector3f p(pt.x, pt.y, pt.z);
			Eigen::Vector3f a(v0.x, v0.y, v0.z);
			Eigen::Vector3f b(v1.x, v1.y, v1.z);
			Eigen::Vector3f c(v2.x, v2.y, v2.z);

			// ʹ��CGAL���㾫ȷ���루�˴���Ϊƽ��ͶӰ��
			Eigen::Vector3f normal = (b - a).cross(c - a).normalized();
			Eigen::Vector3f vec = p - a;
			double dist = std::abs(vec.dot(normal));

			if (dist < min_dist) min_dist = dist;
		}
		total_distance += min_dist;
	}
	return total_distance / cloud->size();
}


int main(int argc, char** argv) {
	
	// ��ȡ��������
	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	if (pcl::io::loadPCDFile<pcl::PointXYZ>("fangjian.pcd", *cloud) == -1) {
		PCL_ERROR("Could not read file 000000.pcd \n");//table_scene_lms400  fangjian
		return -1;
	}
	cout << "ԭʼ����: " << cloud->size() << endl;

	// �㷨��������
	const int K = 20;            // ���ڵ����������������������k=20��xi=280
	const double xi = 5.932;       // �ܶ���ֵ����Ҫ�������ݵ��������䣺k=20��xi=8.0 7.925
	double sigma = 0.1;          // ��˹�˴�������ʼֵ��

	int noise_points = 0;       // ����������
	float noise_mean = 0.0f;       // ������ֵ
	float noise_stddev = 0.1f;     // ������׼��

	// ���Ӹ�˹����
	auto start = high_resolution_clock::now();
	addGaussianNoise(cloud, noise_points, noise_mean, noise_stddev);
	cout << "ԭʼ��������: " << cloud->size() << endl;
	const int K_STAT = 50;          // ͳ���˲�������
	const double STDDEV_MULT = 0.5;  // ��׼�����fangjian��0.5��ȥ�룺0.1��
	const double OMEGA = 1.2;        // ������ֵ��������rabbit1.2
	//�˲���ʼ
	pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZ>);
	/*
	pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor;
	sor.setInputCloud(cloud);
	// ����ƽ��������Ƶ�����ھӵ�����K
	sor.setMeanK(50);
	// ���ñ�׼����ֵϵ��
	sor.setStddevMulThresh(0.359);
	// ִ�й���
	sor.filter(*filtered_cloud);
	*/
	
	//2.�뾶�˲�
	
	pcl::RadiusOutlierRemoval<pcl::PointXYZ> sor;
	sor.setInputCloud(cloud);
	sor.setRadiusSearch(0.5765);//fangjian0.7515
	sor.setMinNeighborsInRadius(15);
	sor.setNegative(false);
	sor.filter(*filtered_cloud);
	
	/*
	// ������
	pcl::console::TicToc timer1;
	timer1.tic();
	auto filtered_stat = improvedStatisticalFilter(cloud, K_STAT, STDDEV_MULT, OMEGA);
	cout << "ͳ���˲���ʱ: " << timer1.toc() / 1000 << "s" << endl;

	sigma = computeAverageDistance(filtered_stat, K);
	const float sigma_sq = sigma * sigma;
	const float two_sigma_sq = 2 * sigma_sq;
	const float adaptive_xi = xi * (1.0f - expf(-sigma / 0.1f));

	pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
	kdtree.setInputCloud(filtered_stat);
	kdtree.setEpsilon(0.1f);

	vector<float> densities(filtered_stat->size(), 0.0f);
	const size_t filtered_size = filtered_stat->size();
	pcl::console::TicToc timer;
	timer.tic();
	// OpenMP�����ܶȼ���
#pragma omp parallel
	{
		vector<int> indices(K + 1);
		vector<float> distances(K + 1);

#pragma omp for schedule(dynamic, 1000)
		for (int i = 0; i < filtered_size; ++i) {
			if (kdtree.nearestKSearch(filtered_stat->points[i], K + 1, indices, distances) > 0) {
				float density = 0.0f;
#ifdef __SSE__
				// ʹ��SIMD���ټ���
				__m128 sum = _mm_setzero_ps();
				const __m128 inv_two_sigma_sq = _mm_set1_ps(-1.0f / two_sigma_sq);
				for (size_t j = 1; j < distances.size(); j += 4) {
					__m128 d = _mm_loadu_ps(&distances[j]);
					__m128 exp_arg = _mm_mul_ps(d, inv_two_sigma_sq);
					sum = _mm_add_ps(sum, fast_exp(exp_arg));
				}
				sum = _mm_hadd_ps(sum, sum);
				sum = _mm_hadd_ps(sum, sum);
				_mm_store_ss(&density, sum);
#else
				for (size_t j = 1; j < distances.size(); ++j) {
					density += expf(-distances[j] / two_sigma_sq);
				}
#endif
				densities[i] = density;
			}
		}
	}

	filtered_cloud->reserve(filtered_size);

	// SIMD���ٹ���
#ifdef __SSE__
	const __m128 threshold_vec = _mm_set1_ps(adaptive_xi);
	for (size_t i = 0; i < densities.size(); i += 4) {
		__m128 dens = _mm_loadu_ps(&densities[i]);
		__m128 mask = _mm_cmpge_ps(dens, threshold_vec);
		int bits = _mm_movemask_ps(mask);
		for (int j = 0; j < 4; ++j) {
			if ((bits & (1 << j)) && (i + j) < filtered_stat->size()) {
				filtered_cloud->push_back(filtered_stat->points[i + j]);
			}
		}
	}
#else
	for (size_t i = 0; i < densities.size(); ++i) {
		if (densities[i] >= adaptive_xi) {
			filtered_cloud->push_back(filtered_stat->points[i]);
		}
	}
#endif
*/
	cout << "ȥ������: " << filtered_cloud->size() << std::endl;
	//cout << "�ܶ��˲���ʱ: " << timer.toc() / 1000 << "s" << endl;
	
	// ����ԭʼ���Ƶ�����
	//pcl::console::TicToc mesh_timer;
	//mesh_timer.tic();
	//auto original_mesh = generateMesh(cloud);
	//cout << "�������ɺ�ʱ: " << mesh_timer.toc() / 1000 << "s" << endl;

	// ����ָ�����
	double cd = computeCD(filtered_cloud, cloud);
	double hd = computeHD(filtered_cloud, cloud);
	//double p2m = computeP2M(filtered_cloud, original_mesh);

	cout << "\n========== ������� ==========" << endl;
	cout << "���Ǿ��� (CD): " << cd << " m" << endl;
	cout << "��˹������ (HD): " << hd << " m" << endl;
	//cout << "�㵽������� (P2M): " << p2m << " m" << endl;
	// MLSƽ��
	//Set up the KDTree
	//pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
	//tree->setInputCloud(cloud);
	//��С���˷�(MLS)����ƽ����������
	//pcl::PointCloud<pcl::PointXYZ>::Ptr mls_points(new pcl::PointCloud<pcl::PointXYZ>);
	//pcl::MovingLeastSquares<pcl::PointXYZ, pcl::PointXYZ> mls;
	//mls.setInputCloud(filtered_cloud);
	//mls.setPolynomialOrder(2);
	//mls.setSearchMethod(tree);
	//mls.setSearchRadius(10);
	//mls.process(*mls_points);
	// ����ȥ����
	//pcl::io::savePCDFileASCII("filtered_000000.pcd", *filtered_cloud);
	//cout << "ƽ������: " << mls_points->size() << std::endl;

	// ���ӻ����
	// �޸ĺ�Ŀ��ӻ�����
	pcl::visualization::PCLVisualizer::Ptr viewer(new pcl::visualization::PCLVisualizer("����ȥ��Ա�"));

	// �������������ӿڣ����0-0.5���Ҳ�0.5-1��
	int v1(0), v2(0);
	viewer->createViewPort(0.0, 0.0, 0.5, 1.0, v1);  // ���ӿ�
	viewer->createViewPort(0.5, 0.0, 1.0, 1.0, v2);  // ���ӿ�

	// ���ñ�����ɫ
	viewer->setBackgroundColor(0.2, 0.2, 0.2, v1);
	viewer->setBackgroundColor(0.3, 0.3, 0.3, v2);

	// ���Ӵ�������ԭʼ���ƣ����ӿڣ�
	pcl::visualization::PointCloudColorHandlerCustom<PointT> noisy_color(cloud, 255, 0, 0); // ��ɫ
	viewer->addPointCloud<PointT>(cloud, noisy_color, "noisy_cloud", v1);

	// ����ȥ���ĵ��ƣ����ӿڣ�
	pcl::visualization::PointCloudColorHandlerCustom<PointT> filtered_color(filtered_cloud, 0, 255, 0); // ��ɫ
	viewer->addPointCloud<PointT>(filtered_cloud, filtered_color, "filtered_cloud", v2);

	// �������ֱ�ע
	viewer->addText("Noisy Point Cloud", 10, 20, "v1_text", v1);
	viewer->addText("Filtered Point Cloud", 10, 20, "v2_text", v2);

	// ���õ�����Ⱦ����
	viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "noisy_cloud");
	viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "filtered_cloud");


	// ���ִ��ڽ���
	while (!viewer->wasStopped()) {
		viewer->spinOnce(100);
	}

	return 0;
}
