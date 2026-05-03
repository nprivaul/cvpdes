import time
import math
import torch
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(0)  # set seed for reproducibility


class SinglePointBSDENet(torch.nn.Module):
    """
    Deep BSDE approach to solve PDE at a single point in space
    """
    def __init__(
        self,
        f_fun,
        deriv_map,
        phi_fun=(lambda x: x),
        x0=None,  # single point in space
        t_lo=0.0,
        t_hi=1.0,
        T=1.0,
        nu=1.0,
        neurons=20,
        layers=5,
        bsde_lr=1e-2,
        weight_decay=0,
        batch_normalization=True,
        epochs=3000,
        device="cpu",
        bsde_activation="tanh",
        verbose=False,
        bsde_nb_time_intervals=4,
        second_order=False,
        **kwargs,
    ):
        super(SinglePointBSDENet, self).__init__()
        # we assume f only depends on the diagonal entry of Gamma
        # hence, idx 0 -> y; idx 1 to d -> z; idx d+1 to 2d -> Gamma
        self.f_fun = f_fun
        self.deriv_map = deriv_map
        self.n, self.dim = deriv_map.shape

        # Set the single point (default to zero if not provided)
        if x0 is None:
            self.x0 = torch.zeros(self.dim, device=device)
        else:
            # Ensure x0 is a tensor with correct dimensions
            if isinstance(x0, (list, tuple, np.ndarray)):
                self.x0 = torch.tensor(x0, dtype=torch.float32, device=device)
            elif isinstance(x0, torch.Tensor):
                self.x0 = x0.to(device)
            else:
                self.x0 = torch.tensor([x0], dtype=torch.float32, device=device)
            
            # Ensure x0 has the right shape
            if self.x0.dim() == 0:
                self.x0 = self.x0.unsqueeze(0)
            
            # If x0 is 1D but dimension doesn't match, broadcast or raise warning
            if self.x0.dim() == 1 and self.x0.shape[0] != self.dim:
                if self.x0.shape[0] == 1:
                    print(f"Warning: x0 has dimension 1 but dim={self.dim}. Broadcasting to {self.dim} dimensions.")
                    self.x0 = self.x0.repeat(self.dim)
                else:
                    raise ValueError(f"x0 shape {self.x0.shape} doesn't match dim={self.dim}")
        
        self.phi_fun = phi_fun
        self.second_order = second_order
        
        if second_order:
            # second order BSDE
            self.anet = torch.nn.ModuleList(
                [
                    torch.nn.ModuleList(
                        [torch.nn.Linear(self.dim, neurons, device=device)]
                        + [torch.nn.Linear(neurons, neurons, device=device) for _ in range(layers)]
                        + [torch.nn.Linear(neurons, self.dim, device=device)]
                    )
                    for _ in range(bsde_nb_time_intervals)
                ]
            )
            self.gnet = torch.nn.ModuleList(
                [
                    torch.nn.ModuleList(
                        [torch.nn.Linear(self.dim, neurons, device=device)]
                        + [torch.nn.Linear(neurons, neurons, device=device) for _ in range(layers)]
                        + [torch.nn.Linear(neurons, self.dim, device=device)]
                    )
                    for _ in range(bsde_nb_time_intervals)
                ]
            )
            self.znet = torch.nn.ModuleList(
                [torch.nn.Linear(self.dim, neurons, device=device)]
                + [torch.nn.Linear(neurons, neurons, device=device) for _ in range(layers)]
                + [torch.nn.Linear(neurons, self.dim, device=device)]
            )
            self.ynet = torch.nn.ModuleList(
                [torch.nn.Linear(self.dim, neurons, device=device)]
                + [torch.nn.Linear(neurons, neurons, device=device) for _ in range(layers)]
                + [torch.nn.Linear(neurons, 1, device=device)]
            )
        else:
            # classical BSDE
            self.znet = torch.nn.ModuleList(
                [
                    torch.nn.ModuleList(
                        [torch.nn.Linear(self.dim, neurons, device=device)]
                        + [torch.nn.Linear(neurons, neurons, device=device) for _ in range(layers)]
                        + [torch.nn.Linear(neurons, self.dim, device=device)]
                    )
                    for _ in range(bsde_nb_time_intervals)
                ]
            )
            self.ynet = torch.nn.ModuleList(
                [torch.nn.Linear(self.dim, neurons, device=device)]
                + [torch.nn.Linear(neurons, neurons, device=device) for _ in range(layers)]
                + [torch.nn.Linear(neurons, 1, device=device)]
            )
        
        self.lr = bsde_lr
        self.weight_decay = weight_decay
        self.t_lo = t_lo
        self.t_hi = t_hi
        self.T = T
        self.nu = nu
        self.nb_time_intervals = bsde_nb_time_intervals
        self.delta_t = (T - t_lo) / bsde_nb_time_intervals

        self.loss = torch.nn.MSELoss()
        self.activation = {
            "tanh": torch.nn.Tanh(),
            "relu": torch.nn.ReLU(),
            "softplus": torch.nn.ReLU(),
        }[bsde_activation]
        self.batch_normalization = batch_normalization
        self.epochs = epochs
        self.device = device
        self.verbose = verbose

    def forward(self, x, variable="y", time_index=0):
        """
        self(x) evaluates the neural network approximation NN(x)
        """
        if variable == "y":
            net = self.ynet
        elif variable == "z":
            net = self.znet if self.second_order else self.znet[time_index]
        elif variable == "g":
            net = self.gnet[time_index]
        elif variable == "a":
            net = self.anet[time_index]
        
        # Ensure input has correct shape (batch dimension)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        for idx, f in enumerate(net[:-1]):
            tmp = f(x)
            tmp = self.activation(tmp)
            if idx == 0:
                x = tmp
            else:
                # resnet
                x = tmp + x

        x = net[-1](x)
        
        # Return with appropriate shape
        if variable == "y":
            # y is scalar
            return x.squeeze()
        else:
            # z, gamma, a are vectors of dimension dim
            if x.dim() > 1:
                return x.squeeze(0)
            return x

    def gen_sample(self):
        """
        Generate Brownian motion paths for a single point
        Returns:
            dw: Brownian increments [nb_time_intervals, dim]
            x: State trajectory [nb_time_intervals+1, dim]
        """
        # Initialize at the single point - ensure it has the right shape
        current_x = self.x0.clone()
        
        # Store the path
        x_path = [current_x.unsqueeze(0)]  # Keep as [1, dim] for consistency
        dw_list = []

        for _ in range(self.nb_time_intervals):
            # Generate Brownian increment for each time step
            dw_step = math.sqrt(self.nu * self.delta_t) * torch.randn(self.dim, device=self.device)
            dw_list.append(dw_step.unsqueeze(0))  # Keep as [1, dim]
            
            # Update state
            current_x = current_x + dw_step
            x_path.append(current_x.unsqueeze(0))

        # Stack results along dimension 0
        dw_tensor = torch.cat(dw_list, dim=0)  # [nb_time_intervals, dim]
        x_tensor = torch.cat(x_path, dim=0)    # [nb_time_intervals+1, dim]
        
        return dw_tensor, x_tensor

    def set_train_mode(self, mode=True):
        """Set the model in training or evaluation mode"""
        super().train(mode)
        if mode and self.batch_normalization:
            # For single point training, we need to handle batch norm specially
            # by setting it to eval mode
            for module in self.modules():
                if isinstance(module, torch.nn.BatchNorm1d):
                    module.eval()

    def train_and_eval(self, debug_mode=False):
        """
        Train the model for a single point
        """
        # Initialize optimizer
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[self.epochs // 3, 2 * self.epochs // 3], gamma=0.1
        )

        start = time.time()
        self.set_train_mode(True)  # training mode
        
        # Store loss history
        loss_history = []
        y_history = []
        
        # Loop through epochs
        for epoch in range(self.epochs):
            # Generate a single path
            dw, x = self.gen_sample()
            
            # Clear gradients
            optimizer.zero_grad()
            
            # Initialize y and z at t=0
            y = self(x[0], variable="y")
            if self.second_order:
                z = self(x[0], variable="z")
                # Ensure z is a vector
                if z.dim() == 0:
                    z = z.unsqueeze(0)
            else:
                z = None
            
            # Time stepping
            for t in range(self.nb_time_intervals):
                if self.second_order:
                    # Second order BSDE
                    gamma = self(x[t], variable="g", time_index=t)
                    a = self(x[t], variable="a", time_index=t)
                    
                    # Ensure gamma and a are vectors
                    if gamma.dim() == 0:
                        gamma = gamma.unsqueeze(0)
                    if a.dim() == 0:
                        a = a.unsqueeze(0)
                    
                    # Prepare f_input: [y, z, gamma] as a flat tensor
                    f_input = torch.cat([y.unsqueeze(0), z, gamma], dim=-1)
                else:
                    # Classical BSDE
                    z = self(x[t], variable="z", time_index=t)
                    # Ensure z is a vector
                    if z.dim() == 0:
                        z = z.unsqueeze(0)
                    f_input = torch.cat([y.unsqueeze(0), z], dim=-1)
                
                # Compute f_fun value
                f_val = self.f_fun(f_input)
                if isinstance(f_val, torch.Tensor) and f_val.dim() > 0:
                    f_val = f_val.squeeze()
                
                # Update y
                y = y - self.delta_t * f_val + torch.dot(z, dw[t])
                
                if self.second_order:
                    # Ensure dw[t] has correct shape for element-wise multiplication
                    if dw[t].dim() == 1:
                        z = z + self.delta_t * a + dw[t] * gamma
                    else:
                        z = z + self.delta_t * a + (dw[t] * gamma).squeeze()
                
                # Add stability check
                if torch.isnan(y) or torch.isinf(y):
                    if self.verbose:
                        print(f"Warning: y became unstable at epoch {epoch}, time step {t}")
                    break
            
            # Compute loss - ensure x[-1] has correct shape for phi_fun
            x_final = x[-1]
            
            # phi_fun expects input with batch dimension (2D) for neural network
            # Add batch dimension if needed
            if x_final.dim() == 1:
                x_final_batch = x_final.unsqueeze(0)  # [1, dim]
            else:
                x_final_batch = x_final
            
            # Call phi_fun
            target = self.phi_fun(x_final_batch)
            
            # Ensure target is a scalar
            if isinstance(target, torch.Tensor):
                if target.dim() > 0:
                    target = target.squeeze()
            
            loss = self.loss(y, target)
            loss_history.append(loss.item())
            y_history.append(y.item() if isinstance(y, torch.Tensor) else y)
            
            # Update model weights
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            # Print loss information
            if epoch % 500 == 0 or epoch + 1 == self.epochs:
                if self.verbose:
                    print(f"Epoch {epoch:5d}: loss = {loss.item():.6f}, y(0) = {y_history[-1]:.6f}")
        
        if self.verbose:
            print(f"\nTraining completed in {time.time() - start:.2f} seconds.")
            print(f"Final loss: {loss_history[-1]:.6f}")
            print(f"Final y(0) value: {y_history[-1]:.6f}")
        
        self.set_train_mode(False)  # evaluation mode
        
        if debug_mode:
            # Plot loss history
            plt.figure(figsize=(10, 6))
            plt.semilogy(loss_history)
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training Loss History')
            plt.grid(True)
            plt.show()
        
        return y_history[-1], loss_history


# Example usage with a simple phi_fun that works with batched input
if __name__ == "__main__":
    # Configurations
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T, dim = 0.05, 3
    
    # Define the single point in space
    x0 = [0.0, 0.0, 0.0]  # Can be changed to any point
    
    # Deriv_map is n x d array defining lambda_1, ..., lambda_n
    deriv_map = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ]
    )

    def f_fun(y):
        """
        y[0] -> no deriv
        y[1:] -> first deriv
        """
        # y is a tensor with shape [dim+1] or [dim+1, 1]
        if y.dim() > 1:
            y = y.squeeze()
        return y[1:].sum() + dim * torch.exp(-y[0]) * (1 - 2 * torch.exp(-y[0]))

    def g_fun(x):
        """
        Simple terminal condition that works with batched input
        """
        # x shape: [batch_size, dim]
        # Sum along dimension 1
        x_sum = x.sum(dim=1)  # [batch_size]
        return torch.log(1 + x_sum ** 2)  # [batch_size]

    # Initialize model and train for single point
    model = SinglePointBSDENet(
        deriv_map=deriv_map,
        f_fun=f_fun,
        phi_fun=g_fun,
        x0=x0,
        t_hi=T,
        T=T,
        device=device,
        verbose=True,
        second_order=True,
        epochs=5000,
        neurons=50,
        batch_normalization=False,  # Disable batch norm for single point
    )
    
    # Train the model
    final_y0, loss_history = model.train_and_eval(debug_mode=True)
    
    print(f"\nResults for point {x0}:")
    print(f"y(0) = {final_y0:.6f}")
    
