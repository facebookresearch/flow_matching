# Flow matching examples

## Image

[Flow matching on images.](image/) Pixel-space image generation on CIFAR-10 and face-blurred ImageNet using continuous and discrete flow matching (includes [load_model_checkpoint.ipynb](image/load_model_checkpoint.ipynb) for checkpoint loading).

## Text

[Flow matching on text.](text/) Text generation on FineWeb-EDU / WikiText-103 using discrete flow matching.

## Notebooks

| Notebook | Description |
| --- | --- |
| [standalone_flow_matching.ipynb](standalone_flow_matching.ipynb) | A concise flow matching example (unconditional and conditional) built in pure PyTorch. |
| [standalone_discrete_flow_matching.ipynb](standalone_discrete_flow_matching.ipynb) | A concise discrete flow matching example built in pure PyTorch. |
| [2d_flow_matching.ipynb](2d_flow_matching.ipynb) | 2D continuous flow matching example on the checkerboard dataset using `flow_matching`. |
| [2d_cnf_maximum_likelihood.ipynb](2d_cnf_maximum_likelihood.ipynb) | 2D continuous normalizing flow trained by maximum likelihood via `ODESolver.compute_likelihood(enable_grad=True)`. |
| [2d_discrete_flow_matching.ipynb](2d_discrete_flow_matching.ipynb) | 2D discrete flow matching example on the checkerboard dataset using `flow_matching`. |
| [2d_multimodal_flow_matching.ipynb](2d_multimodal_flow_matching.ipynb) | 2D multimodal (discrete-continuous) flow matching example on the checkerboard dataset using `flow_matching`. |
| [2d_riemannian_flow_matching_flat_torus.ipynb](2d_riemannian_flow_matching_flat_torus.ipynb) | 2D Riemannian flow matching on a flat torus using `flow_matching`. |
| [2d_riemannian_flow_matching_sphere.ipynb](2d_riemannian_flow_matching_sphere.ipynb) | 2D Riemannian flow matching on a sphere using `flow_matching`. |
| [2d_riemannian_flow_matching_product_manifold.ipynb](2d_riemannian_flow_matching_product_manifold.ipynb) | Riemannian flow matching on a product manifold ($S^2 \times S^1$) using `ProductManifold`. |
| [2d_mean_flows.ipynb](2d_mean_flows.ipynb) | 2D MeanFlows example for one-step and few-step checkerboard generation using `flow_matching`. |
| [2d_rectified_flows.ipynb](2d_rectified_flows.ipynb) | 2D Reflow example with velocity prediction for few-step checkerboard generation using `flow_matching`. |
