import unittest
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace
import asyncio
import main


class BotTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bot = main.CarBot()
        self.msg = SimpleNamespace(chat=SimpleNamespace(type="private"), from_user=SimpleNamespace(id=42),
                                   photo=[], reply_text=AsyncMock())
        self.tasks = []
        self.context = SimpleNamespace(application=self)

    def create_task(self, coro):
        self.tasks.append(asyncio.create_task(coro))

    async def send(self, text):
        self.msg.text = text
        await self.bot.handle(SimpleNamespace(message=self.msg), self.context)

    async def test_group_ignored(self):
        self.msg.chat.type = "group"
        await self.send("/train all")
        self.msg.reply_text.assert_not_called()
        self.assertFalse(self.tasks)

    async def test_start(self):
        for command in ("/start", "/help"):
            self.msg.reply_text.reset_mock()
            await self.send(command)
            self.msg.reply_text.assert_awaited_once_with(main.HELP, parse_mode="HTML")

    async def test_second_user(self):
        self.msg.from_user.id = 7
        await self.send("/train")
        self.assertIn("reply_markup", self.msg.reply_text.await_args.kwargs)

    async def test_train(self):
        await self.send("trenuj modele")
        self.assertIn("reply_markup", self.msg.reply_text.call_args.kwargs)
        with patch("main.train", return_value="OK") as train:
            await self.send("/train ResNet18")
            await self.send("/train cnn")
            await asyncio.gather(*self.tasks)
            train.assert_called_once()
        self.assertEqual(self.bot.active, "resnet")
        self.assertFalse(self.bot.busy)

    def test_brands(self):
        labels = ["Land Rover LR2 SUV 2012", "Tesla Model S Sedan 2012"]
        self.assertEqual(main.catalog(labels, "land rover"), labels[0])
        self.assertIn("Tesla", main.catalog(labels, ""))

    async def test_menu_and_training(self):
        for command in ("train", "/train", "/trenuj", "trenuj modele"):
            await self.send(command)
            keyboard = self.msg.reply_text.await_args.kwargs["reply_markup"].keyboard
            self.assertEqual({b.text for row in keyboard for b in row},
                             {f"/train {key}" for key in [*main.MODELS, "all"]})
        for key in [*main.MODELS, "all"]:
            with patch("main.train", return_value="OK") as train:
                await self.send("/train " + key)
                await asyncio.gather(*self.tasks)
                self.assertEqual([c.args[0] for c in train.call_args_list],
                                 list(main.MODELS) if key == "all" else [key])
                self.assertFalse(self.bot.busy)

    async def test_model_commands(self):
        with patch("main.checkpoint") as ck:
            ck.return_value.exists.return_value = False
            await self.send("/use cnn")
            self.assertIn("/models", self.msg.reply_text.await_args.args[0])
            ck.return_value.exists.return_value = True
            for key, name in main.MODELS.items():
                await self.send("/models")
                self.assertIn(name, self.msg.reply_text.await_args.args[0])
                await self.send("/use " + key)
                self.assertEqual(self.bot.active, key)
                await self.send("/status")
                self.assertIn(name, self.msg.reply_text.await_args.args[0])
            with patch("main.load", return_value={"classes": ["Audi A4", "Tesla S"]}):
                for command in ("/marki", "/brands"):
                    await self.send(command)
                    self.assertIn("Tesla", self.msg.reply_text.await_args.args[0])
                    await self.send(command + " Audi")
                    self.assertEqual("Audi A4", self.msg.reply_text.await_args.args[0])
