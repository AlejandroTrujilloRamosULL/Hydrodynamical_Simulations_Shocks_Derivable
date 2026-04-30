import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Parameters values
gamma = 5/3 
epsilon = 0.01 # size of the shock

# Domain configuration
n = 500 # number of grid points
xi = 0 
xd = 0.5 # diaphragm placement
xf = 1

# Grid
dx = (xf - xi)/n  # sizestep
x = np.arange(xi - dx/2, xf + 3*(dx/2), dx) # ghost-cell extended grid

# Time control of the animation
dt_show = 1e-4
t = 0.
next_show = dt_show + t
t_stop = 0.15
t_target = 0.1
saved_frame = False

# Left and right state initial conditions
rho_0_left = 1
p_0_left = 3.5
v_0_left = 0

rho_0_right = 0.2
p_0_right = 0.5
v_0_right = 0

def smooth_step_function(variable_left, variable_right, x): 
    """
    This functional form for the fluid quantities
    permits differentiable initial conditions via the
    smoothing of the step function
    """
    arg = (x - xd)/(epsilon*dx)
    tanh_term = (1/2)*(1 - np.tanh(arg))*(variable_left - variable_right)
    return variable_right + tanh_term

rho_num = smooth_step_function(rho_0_left, rho_0_right, x=x)
v_num = smooth_step_function(v_0_left, v_0_right, x=x)
p_num = smooth_step_function(p_0_left, p_0_right, x=x)

# Defining the equations of state and conservative variables 
def rho_v_prod_function(rho_num, v_num):
    return rho_num*v_num

def e_num_function(rho_num, v_num, p_num):
    return p_num/(rho_num*(gamma - 1)) + (1/2)*(v_num)**2

def rho_e_prod_function(rho_num, e_num):
    return rho_num*e_num

# Fluxes for each fluids equation: continuity, momentum and energy
def continuity_flux(rho_array, v_array):
    return rho_array*v_array

def momentum_flux(rho_array, v_array, p_array):
    return rho_array*(v_array)**2 + p_array

def energy_flux(rho_array, v_array, p_array, e_array):
    return (rho_array*e_array+ p_array)*v_array

# LF fluxes
def pos_flux_lf(u_array, flux_array, delta_x, delta_t):
    return (1/2)*(flux_array[2:] + flux_array[1:-1]) - (delta_x/(2*delta_t))*(u_array[2:] - u_array[1:-1])

def neg_flux_lf(u_array, flux_array, delta_x, delta_t):
    return (1/2)*(flux_array[:-2] + flux_array[1:-1]) - (delta_x/(2*delta_t))*(u_array[1:-1] - u_array[:-2])

# Substeps of the LWR scheme
def pos_halfstep(u_array, f_array, delta_x, delta_t):
    return (1/2)*(u_array[1:-1] + u_array[2:]) - (1/2)*(delta_t/delta_x)*(f_array[2:] - f_array[1:-1])

def neg_halfstep(u_array, f_array, delta_x, delta_t):
    return (1/2)*(u_array[:-2] + u_array[1:-1]) - (1/2)*(delta_t/delta_x)*(f_array[1:-1] - f_array[:-2])

rho_v_prod = rho_v_prod_function(rho_num, v_num)
e_num = e_num_function(rho_num, v_num, p_num)
rho_e_prod = rho_e_prod_function(rho_num, e_num)

# Flux limiter
def relative_gradient(u_array):
    """
    This function calculates the relative gradient that then will be used 
    to implement the minmod flux limiter in the compounded numerical scheme
    """
    numerator = u_array[1:-1] - u_array[:-2]
    denominator = u_array[2:] - u_array[1:-1]

    r = numerator/denominator

    epsilon = 1e-6
    mask = np.abs(denominator) < epsilon # avoid zero in denominator
    r[mask] = 0

    return r

# minmod limiter
def minmod(r):
    """
    This function calculates the minmod limiter value
    """
    minimum = np.minimum(1, r)
    value = np.maximum(0, minimum)
    return value

# minmod limiter implemented scheme
def pos_Flux(limiter, low_order_pos_flux, high_order_pos_flux):
    return (1 - limiter)*low_order_pos_flux + limiter*high_order_pos_flux

def neg_Flux(limiter, low_order_neg_flux, high_order_neg_flux):
    return (1 - limiter)*low_order_neg_flux + limiter*high_order_neg_flux

def last_step(u_array, pos_Flux, neg_Flux, delta_x, delta_t):
    return u_array[1:-1] - (delta_t/delta_x)*(pos_Flux - neg_Flux)

    
def mach_number(p_0, p_1, gamma):
    """
    This function calculates the Mach number given p_0 (pressure at pre-shock region),
    p_1 (pressure at post-shock region) and the value of the gamma constant.
    """
    gamma_factor = (gamma + 1)/(2*gamma)
    pressure_term = ((p_1/p_0) + (gamma - 1)/(gamma + 1))
    return (gamma_factor*pressure_term)**(1/2)

# Figure settings
fig, (ax1, ax2, ax3) = plt.subplots(nrows=3, ncols=1, sharex=True, figsize=(8, 6))
fig.subplots_adjust(hspace=0.15)

line_rho_num, = ax1.plot([], [], color="blue")
line_v_num, = ax2.plot([], [], color="blue")
line_p_num, = ax3.plot([], [], color="blue")

ax1.set_xlim(xi, xf)
ax1.set_ylim(0, rho_0_left + 1)
ax1.axvline(xd, ymin=0, ymax=rho_0_left + 1, linestyle="dashed", color="black")
ax1.set_ylabel(r'$\rho$', labelpad=8, rotation=0, fontsize=16, fontfamily='serif')
ax1.set_title(r'$t=%.3f$' % t, fontsize=16, fontfamily='serif')
ax1.tick_params(axis='both', which='major', direction='in', length=6, width=1.2, top=True, right=True, labelsize=16)
ax1.tick_params(axis='both', which='minor', direction='in', length=3, width=0.8, top=True, right=True)
ax1.minorticks_on()

ax2.set_xlim(xi, xf)
ax2.set_ylim(0, v_0_left + 2)
ax2.axvline(xd, ymin=0, ymax=2, linestyle="dashed", color="black")
ax2.set_ylabel(r'$v$', labelpad=8, rotation=0, fontsize=16, fontfamily='serif')
ax2.tick_params(axis='both', which='major', direction='in', length=6, width=1.2, top=True, right=True, labelsize=16)
ax2.tick_params(axis='both', which='minor', direction='in', length=3, width=0.8, top=True, right=True)
ax2.minorticks_on()

ax3.set_xlim(xi, xf)
ax3.set_ylim(0, p_0_left + 1)
ax3.axvline(xd, ymin=0, ymax=p_0_left, linestyle="dashed", color="black")
ax3.set_xlabel(r'$x$', labelpad=6, fontsize=16, fontfamily='serif')
ax3.set_ylabel(r'$P$', labelpad=8, rotation=0, fontsize=16, fontfamily='serif')
ax3.tick_params(axis='both', which='major', direction='in', length=6, width=1.2, top=True, right=True, labelsize=16)
ax3.tick_params(axis='both', which='minor', direction='in', length=3, width=0.8, top=True, right=True)
ax3.minorticks_on()

def animate(i):
    """
    This function will be the main loop of our simulation:
      * i : frame number sent by FuncAnimation
      * rho : array that we will plot, take into account that was to be
              initialized outside!
      * t : time variable
      * next_show : time at which we will show the plot,
                    I do it this way as we could have variable dt in the simulations,
                    but we always want the output at the same physical time!
    """
    global t, dt, next_show, t_stop, saved_frame
    while t < min(next_show, t_stop):
        
        # Updating variables
        v_num = rho_v_prod/rho_num
        p_num = (gamma - 1)*(rho_e_prod - (1/2)*((rho_v_prod)**2/rho_num))
        e_num = p_num/(rho_num*(gamma - 1)) + (1/2)*(v_num)**2

        # CFL condition
        cs = np.sqrt((gamma*p_num)/rho_num)
        cfl_param = 0.9
        cfl_condition = (dx/(np.max(np.abs(v_num) + cs)))
        dt = cfl_param*cfl_condition

        # First substep in Lax-Wendroff-Richtmeyer scheme
        f_continuity = continuity_flux(rho_num, v_num)
        f_momentum = momentum_flux(rho_num, v_num, p_num)
        f_energy = energy_flux(rho_num, v_num, p_num,  e_num)

        rho_pos_halfstep = pos_halfstep(rho_num, f_continuity, dx, dt)
        rho_neg_halfstep = neg_halfstep(rho_num, f_continuity, dx, dt)

        rho_v_prod_pos_halfstep = pos_halfstep(rho_v_prod, f_momentum, dx, dt)
        rho_v_prod_neg_halfstep = neg_halfstep(rho_v_prod, f_momentum, dx, dt)

        rho_e_prod_pos_halfstep = pos_halfstep(rho_e_prod, f_energy, dx, dt)
        rho_e_prod_neg_halfstep = neg_halfstep(rho_e_prod, f_energy, dx, dt)

        v_pos_halfstep = rho_v_prod_pos_halfstep/rho_pos_halfstep
        v_neg_halfstep = rho_v_prod_neg_halfstep/rho_neg_halfstep

        e_pos_halfstep = rho_e_prod_pos_halfstep/rho_pos_halfstep
        e_neg_halfstep = rho_e_prod_neg_halfstep/rho_neg_halfstep

        p_pos_halfstep = (gamma - 1)*(rho_e_prod_pos_halfstep - (1/2)*((rho_v_prod_pos_halfstep**2)/(rho_pos_halfstep)))
        p_neg_halfstep = (gamma - 1)*(rho_e_prod_neg_halfstep - (1/2)*((rho_v_prod_neg_halfstep**2)/(rho_neg_halfstep)))

        # Second substep of Lax-Wendroff-Richtmyer scheme
        f_continuity_pos_lwr = continuity_flux(rho_pos_halfstep, v_pos_halfstep)
        f_continuity_neg_lwr = continuity_flux(rho_neg_halfstep, v_neg_halfstep)

        f_momentum_pos_lwr = momentum_flux(rho_pos_halfstep, v_pos_halfstep, p_pos_halfstep)
        f_momentum_neg_lwr = momentum_flux(rho_neg_halfstep, v_neg_halfstep, p_neg_halfstep)

        f_energy_pos_lwr = energy_flux(rho_pos_halfstep, v_pos_halfstep, p_pos_halfstep, e_pos_halfstep)
        f_energy_neg_lwr = energy_flux(rho_neg_halfstep, v_neg_halfstep, p_neg_halfstep, e_neg_halfstep)

        #LF fluxes
        f_continuity_pos_lf = pos_flux_lf(rho_num, f_continuity, dx, dt)
        f_continuity_neg_lf = neg_flux_lf(rho_num, f_continuity, dx, dt)

        f_momentum_pos_lf = pos_flux_lf(rho_v_prod, f_momentum, dx, dt)
        f_momentum_neg_lf = neg_flux_lf(rho_v_prod, f_momentum, dx, dt)

        f_energy_pos_lf = pos_flux_lf(rho_e_prod, f_energy, dx, dt)
        f_energy_neg_lf = neg_flux_lf(rho_e_prod, f_energy, dx, dt)

        # Last step of minmod implemented scheme
        minmod_rho = minmod(relative_gradient(rho_num))
        minmod_rho_v_prod = minmod(relative_gradient(rho_v_prod))
        minmod_rho_e_prod = minmod(relative_gradient(rho_e_prod))

        # Fluxes
        F_continuity_pos = pos_Flux(minmod_rho, f_continuity_pos_lf, f_continuity_pos_lwr)
        F_continuity_neg = neg_Flux(minmod_rho, f_continuity_neg_lf, f_continuity_neg_lwr)

        F_momentum_pos = pos_Flux(minmod_rho_v_prod, f_momentum_pos_lf, f_momentum_pos_lwr)
        F_momentum_neg = neg_Flux(minmod_rho_v_prod, f_momentum_neg_lf, f_momentum_neg_lwr)

        F_energy_pos = pos_Flux(minmod_rho_e_prod, f_energy_pos_lf, f_energy_pos_lwr)
        F_energy_neg = neg_Flux(minmod_rho_e_prod, f_energy_neg_lf, f_energy_neg_lwr)

        # Resulting wuantities
        rho_new = last_step(rho_num, F_continuity_pos, F_continuity_neg, dx, dt)
        rho_v_prod_new = last_step(rho_v_prod, F_momentum_pos, F_momentum_neg, dx, dt)
        rho_e_prod_new = last_step(rho_e_prod, F_energy_pos, F_energy_neg, dx, dt)

        rho_num[1:-1] = rho_new
        rho_v_prod[1:-1] = rho_v_prod_new
        rho_e_prod[1:-1] = rho_e_prod_new

        # We apply Neumann boundary conditions (constant derivative)

        # Right boundary (x=1) 
        rho_num[-1] = rho_num[-2] 
        rho_v_prod[-1] = rho_v_prod[-2] 
        rho_e_prod[-1] = rho_e_prod[-2]

        # Left Boundary (x=0)
        rho_num[0] = rho_num[1]
        rho_v_prod[0] = rho_v_prod[1]
        rho_e_prod[0] = rho_e_prod[1] 

        t += dt   

    next_show = t + dt_show

    # Saving specific frames
    if (not saved_frame) and (t >= t_target):
        fig.savefig(f"frame_t_minmod_{t_target:.3f}.pdf", dpi=300)
        saved_frame = True

    if t >= t_stop:
        plt.close(fig) 

    v_num = rho_v_prod/rho_num
    p_num = (gamma - 1)*(rho_e_prod - (1/2)*((rho_v_prod)**2/rho_num))

    ax1.set_title(r"$t=%.3f$" % t, fontsize=14, fontfamily='serif')
    line_rho_num.set_data(x, rho_num)
    line_v_num.set_data(x, v_num)
    line_p_num.set_data(x, p_num)

ani = animation.FuncAnimation(fig, animate, interval=100, blit=False, cache_frame_data=False)
plt.show()
