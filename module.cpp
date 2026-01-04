#include <ATen/ATen.h>
#include <cmath>
#include <immintrin.h>
#include <iostream>
#include <sys/time.h>
#include <time.h>
#include <torch/extension.h>
#include <vector>

//////////part 0 :setting up the 4D accessors
// Step #1: Understanding Read/Write Accessors for a 2D Tensor
inline float twoDimRead(std::vector<float> &tensor, int &x, int &y,
                        const int &sizeX) {
  // Note that sizeX is the size of a Row, not the number of rows
  return tensor[x * (sizeX) + y];
}

inline void twoDimWrite(std::vector<float> &tensor, int &x, int &y,
                        const int &sizeX, float &val) {
  tensor[x * (sizeX) + y] = val;
}

// Step #2: Implementing Read/Write Accessors for a 4D Tensor
inline float fourDimRead(std::vector<float> &tensor, int &x, int &y, int &z,
                         int &b, const int &sizeX, const int &sizeY,
                         const int &sizeZ) {
  int idx = x * (sizeX * sizeY * sizeZ) + y * (sizeY * sizeZ) + z * sizeZ + b;
  return tensor[idx];
}

inline void fourDimWrite(std::vector<float> &tensor, int &x, int &y, int &z,
                         int &b, const int &sizeX, const int &sizeY,
                         const int &sizeZ, float &val) {
  int idx = x * (sizeX * sizeY * sizeZ) + y * (sizeY * sizeZ) + z * sizeZ + b;
  tensor[idx] = val;
}

// Helper Function to Format Tensors into Vectors
std::vector<float> formatTensor(torch::Tensor tensor) {
  tensor = tensor.flatten();
  tensor = tensor.contiguous();
  std::vector<float> vec(tensor.data_ptr<float>(),
                         tensor.data_ptr<float>() + tensor.numel());
  return vec;
}

// ---------------------------------------------------------- //
////////////attention implementation//////////
///////////part 1: naive attention///////////

torch::Tensor myNaiveAttention(torch::Tensor QTensor, torch::Tensor KTensor,
                               torch::Tensor VTensor, torch::Tensor QK_tTensor,
                               int B, int H, int N, int d) {

  // Q, K, V are passed in with Shape: (B, H, N, d)
  // QK^t Intermediate Tensor has Shape (N, N)

  // Make O Tensor with Shape (B, H, N, d)
  at::Tensor OTensor = at::zeros({B, H, N, d}, at::kFloat);

  // Format O, Q, K, and V tensors into 4D vectors
  std::vector<float> O = formatTensor(OTensor);
  std::vector<float> Q = formatTensor(QTensor);
  std::vector<float> K = formatTensor(KTensor);
  std::vector<float> V = formatTensor(VTensor);

  // Format QK_t Tensor into a 2D vector.
  std::vector<float> QK_t = formatTensor(QK_tTensor);

  // 1. QK^T = Q * K^T
  for (int b = 0; b < B; b++) {
    for (int h = 0; h < H; h++) {

      // Compute QK^T
      for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
          float sum = 0.0f;
          for (int k = 0; k < d; k++) {
            float q_val = fourDimRead(Q, b, h, i, k, H, N, d);
            float k_val = fourDimRead(K, b, h, j, k, H, N, d);
            sum += q_val * k_val;
          }
          twoDimWrite(QK_t, i, j, N, sum);
        }
      }

      // 2. Softmax
      for (int i = 0; i < N; i++) {
        float max_val = -1e20f; // Initialize with a very small number
        // Find max for numerical stability
        for (int j = 0; j < N; j++) {
          float val = twoDimRead(QK_t, i, j, N);
          if (val > max_val) {
            max_val = val;
          }
        }

        float sum_exp = 0.0f;
        // Compute exponentials
        for (int j = 0; j < N; j++) {
          float val = twoDimRead(QK_t, i, j, N);
          float exp_val = exp(val - max_val);
          twoDimWrite(QK_t, i, j, N, exp_val);
          sum_exp += exp_val;
        }

        // Normalize
        for (int j = 0; j < N; j++) {
          float val = twoDimRead(QK_t, i, j, N);
          val /= sum_exp;
          twoDimWrite(QK_t, i, j, N, val);
        }
      }

      // 3. O = QK_t * V
      for (int i = 0; i < N; i++) {
        for (int j = 0; j < d; j++) {
          float sum = 0.0f;
          for (int k = 0; k < N; k++) {
            float att_val = twoDimRead(QK_t, i, k, N);
            float v_val = fourDimRead(V, b, h, k, j, H, N, d);
            sum += att_val * v_val;
          }
          fourDimWrite(O, b, h, i, j, H, N, d, sum);
        }
      }
    }
  }

  // Helper Function to Format Tensors into Vectors, returns a torch::Tensor //
  return torch::from_blob(O.data(), {B, H, N, d},
                          torch::TensorOptions().dtype(torch::kFloat32))
      .clone();
}

///////////////////////////////////////////////////////////////////
/////// Part 2: Blocked Matrix Multiply and Unfused Softmax ///////
torch::Tensor myUnfusedAttentionBlocked(torch::Tensor QTensor,
                                        torch::Tensor KTensor,
                                        torch::Tensor VTensor,
                                        torch::Tensor QK_tTensor, int B, int H,
                                        int N, int d) {

  // Q, K, V are passed in with Shape: (B, H, N, d)
  // QK^t Intermediate Tensor has Shape (N, N)

  // Make O Tensor with Shape (B, H, N, d)
  at::Tensor OTensor = at::zeros({B, H, N, d}, at::kFloat);

  // Format O, Q, K, and V tensors into 4D vectors
  std::vector<float> O = formatTensor(OTensor);
  std::vector<float> Q = formatTensor(QTensor);
  std::vector<float> K = formatTensor(KTensor);
  std::vector<float> V = formatTensor(VTensor);

  // Format QK_t Tensor into a 2D vector.
  std::vector<float> QK_t = formatTensor(QK_tTensor);

// -------- implementation of part 2-------- //
#define BLOCK_SIZE 64

  for (int b = 0; b < B; b++) {
    for (int h = 0; h < H; h++) {

      // 0. Zero out QK_t for the current batch/head
      std::fill(QK_t.begin(), QK_t.end(), 0.0f);

      // 1. QK^T = Q * K^T (Blocked)
      // Blocked Loop Order: ii, jj, kk -> i, j, k
      for (int ii = 0; ii < N; ii += BLOCK_SIZE) {
        for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
          for (int kk = 0; kk < d; kk += BLOCK_SIZE) {

            // Loop limits
            int i_max = std::min(ii + BLOCK_SIZE, N);
            int j_max = std::min(jj + BLOCK_SIZE, N);
            int k_max = std::min(kk + BLOCK_SIZE, d);

            for (int i = ii; i < i_max; i++) {
              for (int j = jj; j < j_max; j++) {
                float sum = twoDimRead(QK_t, i, j, N);
                for (int k = kk; k < k_max; k++) {
                  float q_val = fourDimRead(Q, b, h, i, k, H, N, d);
                  float k_val = fourDimRead(K, b, h, j, k, H, N, d);
                  sum += q_val * k_val;
                }
                twoDimWrite(QK_t, i, j, N, sum);
              }
            }
          }
        }
      }

      // 2. Unfused Softmax (Row-wise)
      for (int i = 0; i < N; i++) {
        // Find max
        float max_val = -1e20f;
        for (int j = 0; j < N; j++) {
          float val = twoDimRead(QK_t, i, j, N);
          if (val > max_val) {
            max_val = val;
          }
        }

        // Exponentials and Sum
        float sum_exp = 0.0f;
        for (int j = 0; j < N; j++) {
          float val = twoDimRead(QK_t, i, j, N);
          float exp_val = exp(val - max_val);
          twoDimWrite(QK_t, i, j, N, exp_val);
          sum_exp += exp_val;
        }

        // Normalize
        for (int j = 0; j < N; j++) {
          float val = twoDimRead(QK_t, i, j, N);
          val /= sum_exp;
          twoDimWrite(QK_t, i, j, N, val);
        }
      }

      // 3. O = QK_t * V (Blocked)
      // QK_t (N, N) * V (N, d) -> O (N, d)
      // Blocked Loop Order: ii, jj, kk -> i, j, k

      for (int ii = 0; ii < N; ii += BLOCK_SIZE) {
        for (int jj = 0; jj < d; jj += BLOCK_SIZE) {
          for (int kk = 0; kk < N; kk += BLOCK_SIZE) {

            int i_max = std::min(ii + BLOCK_SIZE, N);
            int j_max = std::min(jj + BLOCK_SIZE, d);
            int k_max = std::min(kk + BLOCK_SIZE, N);

            for (int i = ii; i < i_max; i++) {
              for (int j = jj; j < j_max; j++) {
                float sum = fourDimRead(O, b, h, i, j, H, N, d);
                for (int k = kk; k < k_max; k++) {
                  float p_val = twoDimRead(QK_t, i, k, N);
                  float v_val = fourDimRead(V, b, h, k, j, H, N, d);
                  sum += p_val * v_val;
                }
                fourDimWrite(O, b, h, i, j, H, N, d, sum);
              }
            }
          }
        }
      }
    }
  }

  // Helper Function to Format Tensors into Vectors, returns a torch::Tensor //
  return torch::from_blob(O.data(), {B, H, N, d},
                          torch::TensorOptions().dtype(torch::kFloat32))
      .clone();
}

// ---------------------------------------------------------- //
///////////part 3: fused attention///////////

torch::Tensor myFusedAttention(torch::Tensor QTensor, torch::Tensor KTensor,
                               torch::Tensor VTensor, torch::Tensor temp, int B,
                               int H, int N, int d) {

  // Q, K, V are passed in with Shape: (B, H, N, d)

  // Make O Tensor with Shape (B, H, N, d)
  // and O Row Tensor with Shape (N)
  at::Tensor OTensor = at::zeros({B, H, N, d}, at::kFloat);
  at::Tensor ORowTensor = at::zeros({N}, at::kFloat);

  // Format O, Q, K, and V tensors into 4D vectors
  std::vector<float> O = formatTensor(OTensor);
  std::vector<float> Q = formatTensor(QTensor);
  std::vector<float> K = formatTensor(KTensor);
  std::vector<float> V = formatTensor(VTensor);

  // Format ORow Tensor into a 1D vector
  // Can simply access this as ORow[i]
  std::vector<float> ORow = formatTensor(ORowTensor);

  // -------- implementation of part 3-------- //
  // Format temp tensor into a 2D vector to use as thread-local storage
  std::vector<float> t = formatTensor(temp);

// Parallelize over Batch, Heads, and Sequence Length
#pragma omp parallel for collapse(3)
  for (int b = 0; b < B; b++) {
    for (int h = 0; h < H; h++) {
      for (int i = 0; i < N; i++) {

        // Get thread identifier to access unique row in temp
        int tid = omp_get_thread_num();

        // 1. Compute QK^T row for this sequence element
        // We compute the dot product of Q[b][h][i] with K[b][h][j] for all j
        // and store it in t[tid][j]
        for (int j = 0; j < N; j++) {
          float sum = 0.0f;
          for (int k = 0; k < d; k++) {
            float q_val = fourDimRead(Q, b, h, i, k, H, N, d);
            float k_val = fourDimRead(K, b, h, j, k, H, N, d);
            sum += q_val * k_val;
          }
          // Use thread_id as the 'row' index for the temporary buffer
          twoDimWrite(t, tid, j, N, sum);
        }

        // 2. Compute Softmax components

        // Find Max
        float max_val = -1e20f;
        for (int j = 0; j < N; j++) {
          float val = twoDimRead(t, tid, j, N);
          if (val > max_val) {
            max_val = val;
          }
        }

        // Compute Exponentials and Sum
        float sum_exp = 0.0f;
        for (int j = 0; j < N; j++) {
          float val = twoDimRead(t, tid, j, N);
          float exp_val = exp(val - max_val);
          twoDimWrite(t, tid, j, N, exp_val);
          sum_exp += exp_val;
        }

        // Normalize
        for (int j = 0; j < N; j++) {
          float val = twoDimRead(t, tid, j, N);
          val /= sum_exp;
          twoDimWrite(t, tid, j, N, val);
        }

        // 3. Compute Weighted Sum O = Attention * V
        // O[b][h][i][:] = sum_j (Attention[i][j] * V[b][h][j][:])
        for (int k = 0; k < d; k++) {
          float sum = 0.0f;
          for (int j = 0; j < N; j++) {
            float att_val = twoDimRead(t, tid, j, N);
            float v_val = fourDimRead(V, b, h, j, k, H, N, d);
            sum += att_val * v_val;
          }
          fourDimWrite(O, b, h, i, k, H, N, d, sum);
        }
      }
    }
  }

  // Helper Function to Format Tensors into Vectors, returns a torch::Tensor //
  return torch::from_blob(O.data(), {B, H, N, d},
                          torch::TensorOptions().dtype(torch::kFloat32))
      .clone();
}

// ---------------------------------------------------------- //
///////////part 4: flash attention///////////

torch::Tensor myFlashAttention(torch::Tensor QTensor, torch::Tensor KTensor,
                               torch::Tensor VTensor, torch::Tensor QiTensor,
                               torch::Tensor KjTensor, torch::Tensor VjTensor,
                               torch::Tensor SijTensor, torch::Tensor PijTensor,
                               torch::Tensor PVTensor, torch::Tensor OiTensor,
                               torch::Tensor LTensor, torch::Tensor LiTensor,
                               torch::Tensor LijTensor,
                               torch::Tensor LnewTensor, int Bc, int Br, int B,
                               int H, int N, int d) {

  // Q, K, V are passed in with Shape: (B, H, N, d)
  // Sij, Pij are passed in with Shape: (Br, Bc)
  // Kj, Vj are passed in with Shape: (Bc, d)
  // Qi, Oi, and PV  are passed in with Shape: (Br, d)
  // L in passed in with Shape: (N)
  // Li, Lij, and Lnew are passed in with shape (Br)

  // Make O Tensor with Shape (B, H, N, d)
  at::Tensor OTensor = at::zeros({B, H, N, d}, at::kFloat);

  // Format All Tensors into Vectors
  std::vector<float> O = formatTensor(OTensor);
  std::vector<float> Q = formatTensor(QTensor);
  std::vector<float> K = formatTensor(KTensor);
  std::vector<float> V = formatTensor(VTensor);
  std::vector<float> Sij = formatTensor(SijTensor);
  std::vector<float> Pij = formatTensor(PijTensor);
  std::vector<float> Kj = formatTensor(KjTensor);
  std::vector<float> Vj = formatTensor(VjTensor);
  std::vector<float> Qi = formatTensor(QiTensor);
  std::vector<float> Oi = formatTensor(OiTensor);
  std::vector<float> l = formatTensor(LTensor);
  std::vector<float> PV = formatTensor(PVTensor);
  std::vector<float> li = formatTensor(LiTensor);
  std::vector<float> lij = formatTensor(LijTensor);
  std::vector<float> lnew = formatTensor(LnewTensor);

  ///////////part 4: flash attention///////////

  // Helper Function to Format Tensors into Vectors, returns a torch::Tensor //
  return torch::from_blob(O.data(), {B, H, N, d},
                          torch::TensorOptions().dtype(torch::kFloat32))
      .clone();
}

/* Bindings for Python, it exports the functions to Python */
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("myNaiveAttention", &myNaiveAttention, "Naive Attention");
  m.def("myUnfusedAttentionBlocked", &myUnfusedAttentionBlocked,
        " Blocked Unfused Attention");
  m.def("myFusedAttention", &myFusedAttention, "Fused Attention");
  m.def("myFlashAttention", &myFlashAttention, "Flash Attention");
  m.def("twoDimRead", &twoDimRead, "twoDimRead");
  m.def("fourDimRead", &fourDimRead, "fourDimRead");
}
