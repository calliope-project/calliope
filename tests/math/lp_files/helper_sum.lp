\* Source Pyomo model name=None *\

min
objectives(dummy_obj)(0):
+2.0 ONE_VAR_CONSTANT

s.t.

c_u_constraints(test)(a__test_supply_elec__electricity)_:
+0.5 variables(flow_cap)(a__test_supply_elec__electricity)
-0.5 variables(flow_cap)(a__test_demand_elec__electricity)
-0.5 variables(flow_cap)(a__test_link_a_b_elec__electricity)
-0.5 variables(flow_cap)(a__test_storage__electricity)
<= 0.0

c_u_constraints(test)(b__test_supply_elec__electricity)_:
+0.5 variables(flow_cap)(b__test_supply_elec__electricity)
-0.5 variables(flow_cap)(b__test_demand_elec__electricity)
-0.5 variables(flow_cap)(b__test_link_a_b_elec__electricity)
-0.5 variables(flow_cap)(b__test_storage__electricity)
<= 0.0

bounds
   1 <= ONE_VAR_CONSTANT <= 1
   0.0 <= variables(flow_cap)(a__test_supply_elec__electricity) <= 10.0
   0.0 <= variables(flow_cap)(a__test_demand_elec__electricity) <= +inf
   0.0 <= variables(flow_cap)(a__test_link_a_b_elec__electricity) <= 10.0
   0.0 <= variables(flow_cap)(a__test_storage__electricity) <= 10.0
   0.0 <= variables(flow_cap)(b__test_supply_elec__electricity) <= 10.0
   0.0 <= variables(flow_cap)(b__test_demand_elec__electricity) <= +inf
   0.0 <= variables(flow_cap)(b__test_link_a_b_elec__electricity) <= 10.0
   0.0 <= variables(flow_cap)(b__test_storage__electricity) <= 10.0
end
