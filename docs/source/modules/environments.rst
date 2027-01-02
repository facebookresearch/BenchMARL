
benchmarl.environments
======================
.. currentmodule:: benchmarl.environments

.. contents:: Contents
    :local:

Here you can find the :ref:`environment table <environment-table>`.

Common
------

.. autosummary::
   :nosignatures:
   :toctree: ../generated
   :template: autosummary/class_no_undoc.rst

   Task
   TaskClass


VMAS
----

.. autosummary::
   :nosignatures:
   :toctree: ../generated
   :template: autosummary/class.rst

   VmasTask



PettingZoo
----------

.. autosummary::
   :nosignatures:
   :toctree: ../generated
   :template: autosummary/class.rst

   PettingZooTask


MaMuJoCo
--------

Each scenario has one default partition. Changing ``agent_conf`` or
``agent_obsk`` can change which agents have matching observation and action
shapes and can therefore share a policy. Record both settings when comparing
runs. The two inverted pendulum tasks have one agent each.

The adapter retains the shared reward, global state and separate termination
and truncation signals. It omits simulator ``info`` fields, including
``x_velocity`` and ``reward_ctrl`` in HalfCheetah, because the keys can
change after reset and TorchRL expects a fixed set.

.. note::

   In Pusher ``3p``, the adapter uses the actual shoulder joint names to
   break a sorting tie in Gymnasium-Robotics 1.4.3. For the shoulder agent,
   positions and velocities are paired in lift, pan, upper-arm order. At
   observation radii of two or more the elbow agent can also see reordered
   entries. Check the input order before reusing a native Pusher policy.

   CoupledHalfCheetah, Humanoid, HumanoidStandup and ManySegmentAnt retain
   the joint mappings from that release. See the upstream reports on
   `joint observations <https://github.com/Farama-Foundation/Gymnasium-Robotics/issues/403>`__
   and `ManySegmentAnt indices <https://github.com/Farama-Foundation/Gymnasium-Robotics/pull/367>`__
   before interpreting individual joint features.

.. autosummary::
   :nosignatures:
   :toctree: ../generated
   :template: autosummary/class.rst

   MaMuJoCoTask


SMACv2
------

.. autosummary::
   :nosignatures:
   :toctree: ../generated
   :template: autosummary/class.rst

   Smacv2Task


MeltingPot
----------

.. autosummary::
   :nosignatures:
   :toctree: ../generated
   :template: autosummary/class.rst

   MeltingPotTask


MAgent2
-------

.. autosummary::
   :nosignatures:
   :toctree: ../generated
   :template: autosummary/class.rst

   MAgentTask
