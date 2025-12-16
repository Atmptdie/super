#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/transform.h>
#include <thrust/inner_product.h>
#include <thrust/fill.h>
#include <thrust/copy.h>

#include <data.h>

template <typename Numeric = StorageType>
class DeviceMatrixImpl
{
public:
    using Size = Dimensions;
    using Vector = thrust::device_vector<Numeric>;

    DeviceMatrixImpl() = delete;

    DeviceMatrixImpl(int M, int N)
        : content_((M + 1) * (N + 1)), size_{M, N}, actual_size_{M + 1, N + 1}
    {
        thrust::fill(content_.begin(), content_.end(), Numeric{0});
    }

    explicit DeviceMatrixImpl(const Size &size)
        : content_((size.M + 1) * (size.N + 1)),
          size_{size.M, size.N},
          actual_size_{size.M + 1, size.N + 1}
    {
        thrust::fill(content_.begin(), content_.end(), Numeric{0});
    }

    explicit DeviceMatrixImpl(const MatrixImpl<Numeric> &host_mat)
        : size_{host_mat.GetSize()}, actual_size_{host_mat.GetActualSize()}
    {
        int total = actual_size_.M * actual_size_.N;
        content_.resize(total);
        thrust::copy(host_mat.data(), host_mat.data() + total, content_.begin());
    }

    MatrixImpl<Numeric> ToHost() const
    {
        MatrixImpl<Numeric> host(actual_size_.M - 1, actual_size_.N - 1);
        int total = actual_size_.M * actual_size_.N;
        thrust::copy(content_.begin(), content_.end(), host.data());
        return host;
    }

    int GetFlatIndex(int i, int j) const
    {
        return j * actual_size_.M + i;
    }

    const Size &GetSize() const
    {
        return size_;
    }

    const Size &GetActualSize() const
    {
        return actual_size_;
    }

    typename Vector::iterator begin() { return content_.begin(); }
    typename Vector::iterator end() { return content_.end(); }
    typename Vector::const_iterator begin() const { return content_.begin(); }
    typename Vector::const_iterator end() const { return content_.end(); }

    Numeric *data()
    {
        return thrust::raw_pointer_cast(content_.data());
    }
    const Numeric *data() const
    {
        return thrust::raw_pointer_cast(content_.data());
    }

private:
    Vector content_;
    Size size_;
    Size actual_size_;
};

using DeviceMatrix = DeviceMatrixImpl<StorageType>;

template <class Func>
inline void DeviceMatApply(DeviceMatrix *dest, const DeviceMatrix &src, Func func)
{
    const auto &full_size = dest->GetActualSize();
    int total = full_size.M * full_size.N;

    thrust::transform(
        dest->begin(), dest->begin() + total,
        src.begin(),
        dest->begin(),
        func // func: __host__ __device__ Numeric(Numeric, Numeric)
    );
}

inline void DeviceMatSub(DeviceMatrix *dest, const DeviceMatrix &src)
{
    const auto &full_size = dest->GetActualSize();
    int total = full_size.M * full_size.N;

    thrust::transform(
        dest->begin(), dest->begin() + total,
        src.begin(),
        dest->begin(),
        thrust::minus<StorageType>());
}

inline void DeviceMatMulPlain(DeviceMatrix *dest, const DeviceMatrix &src)
{
    const auto &full_size = dest->GetActualSize();
    int total = full_size.M * full_size.N;

    thrust::transform(
        dest->begin(), dest->begin() + total,
        src.begin(),
        dest->begin(),
        thrust::multiplies<StorageType>());
}

inline void DeviceMatAdd(DeviceMatrix *dest, const DeviceMatrix &src)
{
    const auto &full_size = dest->GetActualSize();
    int total = full_size.M * full_size.N;

    thrust::transform(
        dest->begin(), dest->begin() + total,
        src.begin(),
        dest->begin(),
        thrust::plus<StorageType>());
}

inline StorageType DeviceDot(const DeviceMatrix &first, const DeviceMatrix &second)
{
    const auto &full_size = first.GetActualSize();
    int total = full_size.M * full_size.N;

    return thrust::inner_product(
        first.begin(), first.begin() + total,
        second.begin(),
        StorageType{0});
}

inline void DeviceSaveCSV(const DeviceMatrix &dev_mat, const std::string &out_path)
{
    const auto &full_size = dev_mat.GetActualSize();
    int total = full_size.M * full_size.N;

    thrust::host_vector<StorageType> host_vec(total);
    thrust::copy(dev_mat.begin(), dev_mat.begin() + total, host_vec.begin());

    std::ofstream out(out_path);
    out << "i,j,value\n";
    for (int j = 0; j < full_size.N; ++j)
    {
        for (int i = 0; i < full_size.M; ++i)
        {
            int idx = j * full_size.M + i;
            out << i << "," << j << "," << host_vec[idx] << "\n";
        }
    }
}
