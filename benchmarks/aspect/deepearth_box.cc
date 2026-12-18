/*
  ASPECT plugin for the DeepEarth <-> ASPECT comparison (free-slip unit box).

  Material model "deepearth box": incompressible, body force Ra*T' upward with
  T = 1 - z + A sin(pi z) cos(k pi x) evaluated exactly at each point, and
  viscosity
     constant : 1
     tdep     : exp(E (1 - T))                      (CitcomCU TDEPV rheol 0)
     sdepv    : 2 eta_T / (1 + (4 eta_T edot_II / sigma_t)^(1-1/n)), eta_T = 1
                (CitcomCU SDEPV, edot_II = sqrt(e:e/2))
  Postprocessor "deepearth velocity dump": writes x z u w at every velocity
  support point to <output>/velocity_dump.txt.

  Like ASPECT itself, this file is GPL-2.0-or-later (it links ASPECT).
*/
#include <aspect/material_model/interface.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_access.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/mapping_q1.h>
#include <fstream>

namespace aspect
{
  using namespace dealii;

  template <int dim>
  class DeepEarthBox : public MaterialModel::Interface<dim>
  {
    public:
      void evaluate(const MaterialModel::MaterialModelInputs<dim> &in,
                    MaterialModel::MaterialModelOutputs<dim> &out) const override
      {
        const double PI = numbers::PI;
        for (unsigned int i = 0; i < in.n_evaluation_points(); ++i)
          {
            const double x = in.position[i][0], z = in.position[i][1];
            const double T = 1. - z + A * std::sin(PI * z) * std::cos(k * PI * x);
            double eta = 1.;
            if (law == "tdep")
              eta = std::exp(E * (1. - T));
            else if (law == "sdepv" && in.requests_property(MaterialModel::MaterialProperties::viscosity)
                     && in.strain_rate.size() > 0)
              {
                const SymmetricTensor<2,dim> e = in.strain_rate[i];
                const double edot = std::max(std::sqrt(0.5 * (e * e)), 1e-300);
                eta = 2. / (1. + std::pow(4. * edot / sigma_t, 1. - 1. / n));
              }
            out.viscosities[i] = eta;
            out.densities[i] = -Ra * T;     // gravity |g| = 1 downward -> force +Ra T z
            out.compressibilities[i] = 0;
            out.specific_heat[i] = 1;
            out.thermal_expansion_coefficients[i] = 0;
            out.thermal_conductivities[i] = 1;
          }
      }
      bool is_compressible() const override { return false; }
      static void declare_parameters(ParameterHandler &prm)
      {
        prm.enter_subsection("Material model");
        prm.enter_subsection("DeepEarth box");
        prm.declare_entry("Law", "constant", Patterns::Selection("constant|tdep|sdepv"), "");
        prm.declare_entry("Ra", "1e4", Patterns::Double(), "");
        prm.declare_entry("A", "1", Patterns::Double(), "");
        prm.declare_entry("k", "1", Patterns::Double(), "");
        prm.declare_entry("E", "9.210340371976184", Patterns::Double(), "");
        prm.declare_entry("n", "3", Patterns::Double(), "");
        prm.declare_entry("sigma_t", "100", Patterns::Double(), "");
        prm.leave_subsection();
        prm.leave_subsection();
      }
      void parse_parameters(ParameterHandler &prm) override
      {
        prm.enter_subsection("Material model");
        prm.enter_subsection("DeepEarth box");
        law = prm.get("Law");
        Ra = prm.get_double("Ra"); A = prm.get_double("A"); k = prm.get_double("k");
        E = prm.get_double("E"); n = prm.get_double("n"); sigma_t = prm.get_double("sigma_t");
        prm.leave_subsection();
        prm.leave_subsection();
        this->model_dependence.viscosity = (law == "sdepv") ? MaterialModel::NonlinearDependence::strain_rate
                                                             : MaterialModel::NonlinearDependence::none;
        this->model_dependence.density = MaterialModel::NonlinearDependence::none;
        this->model_dependence.compressibility = MaterialModel::NonlinearDependence::none;
        this->model_dependence.specific_heat = MaterialModel::NonlinearDependence::none;
        this->model_dependence.thermal_conductivity = MaterialModel::NonlinearDependence::none;
      }
    private:
      std::string law;
      double Ra, A, k, E, n, sigma_t;
  };

  template <int dim>
  class DeepEarthVelocityDump : public Postprocess::Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        std::map<types::global_dof_index, Point<dim>> pts;
        DoFTools::map_dofs_to_support_points(MappingQ1<dim>(), this->get_dof_handler(), pts);
        const auto &sol = this->get_solution();
        const unsigned int c0 = this->introspection().component_indices.velocities[0];
        const auto &fe = this->get_fe();
        std::vector<types::global_dof_index> idx(fe.dofs_per_cell);
        std::map<types::global_dof_index, std::pair<types::global_dof_index,types::global_dof_index>> pairs;
        for (const auto &cell : this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(idx);
              // pair the x and z dofs of each support point
              std::map<std::pair<double,double>, std::array<types::global_dof_index,2>> loc;
              for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
                {
                  const unsigned int c = fe.system_to_component_index(i).first;
                  if (c == c0 || c == c0 + 1)
                    {
                      const Point<dim> &p = pts[idx[i]];
                      loc[{p[0], p[1]}][c - c0] = idx[i];
                    }
                }
              for (const auto &l : loc)
                pairs[l.second[0]] = {l.second[0], l.second[1]};
            }
        // one file per MPI rank (velocity_dump.txt on 1 rank)
        const unsigned int rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
        const unsigned int nproc = Utilities::MPI::n_mpi_processes(this->get_mpi_communicator());
        std::ofstream f(this->get_output_directory() + "velocity_dump" +
                        (nproc > 1 ? "." + std::to_string(rank) : std::string()) + ".txt");
        f.precision(16);
        for (const auto &pr : pairs)
          if (this->get_solution().locally_owned_elements().is_element(pr.second.first))
          {
            const Point<dim> &p = pts[pr.second.first];
            f << p[0] << ' ' << p[1] << ' ' << sol[pr.second.first] << ' ' << sol[pr.second.second] << '\n';
          }
        return {"velocity dump", "velocity_dump.txt"};
      }
  };
}

namespace aspect
{
  ASPECT_REGISTER_MATERIAL_MODEL(DeepEarthBox, "deepearth box", "deepearth comparison box material")
  ASPECT_REGISTER_POSTPROCESSOR(DeepEarthVelocityDump, "deepearth velocity dump", "dump velocity at support points")
}
