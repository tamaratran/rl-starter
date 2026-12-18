"""Import worlds once to register the example Gymnasium environments."""

from gymnasium.envs.registration import register

register(id="Whim/Shop-v0", entry_point="worlds.shop:Shop", max_episode_steps=16)
register(id="Whim/Marble-v0", entry_point="worlds.marble:Marble", max_episode_steps=160)
register(id="Whim/Dockyard-v0", entry_point="truckpark.env:DockyardEnv")
register(id="Whim/Dockyard3D-v0", entry_point="worlds.dockyard3d:Dockyard3DEnv")
register(id="Whim/GroceryCheckout-v0", entry_point="worlds.grocery:GroceryCheckout")
register(id="Whim/Cameraman-v0", entry_point="worlds.cameraman:Cameraman")
register(id="Whim/Concert-v0", entry_point="worlds.concert:Concert")
register(id="Whim/Concert3D-v0", entry_point="worlds.concert3d:Concert3D")
register(id="Whim/Grocery3D-v0", entry_point="worlds.grocery3d:Grocery3D")
register(id="Whim/PocketCube-v0", entry_point="worlds.pocket_cube:PocketCube")
register(id="Whim/Rubik-v0", entry_point="worlds.rubik:Rubik")
register(id="Whim/Pyraminx-v0", entry_point="worlds.pyraminx:Pyraminx")
register(id="Whim/HotelCheckout-v0", entry_point="worlds.hotel:HotelCheckout")
register(id="Whim/Spacewalk-v0", entry_point="worlds.spacewalk:Spacewalk")
register(id="Whim/Keysound-v0", entry_point="worlds.keysound:Keysound")
register(id="Whim/Backwards-v0", entry_point="worlds.backwards:Backwards")
register(id="Whim/Maze-v0", entry_point="worlds.maze:Maze")
register(id="Whim/PokerShowdown-v0", entry_point="worlds.poker:PokerShowdown")
register(id="Whim/Shuffle-v0", entry_point="worlds.shuffle:Shuffle")
register(id="Whim/LastAlarm-v0", entry_point="worlds.alarm:LastAlarm")
