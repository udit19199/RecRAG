Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 1 items.

=== ITEM id=37beed8ff2d04df8 ===
Gold sentences and facts:
Sentence 0: Alternatively, you could buy a gift card to a store like GameStop (Amazon, GameStop), which is useful if you don’t know which console your giftee prefers or want to give them the option of buying accessories and games.
  Fact 0.0: Buying a gift card to a store like GameStop is an alternative gift option.
  Fact 0.1: A GameStop gift card can be bought on Amazon.
  Fact 0.2: A GameStop gift card can be bought at GameStop.
  Fact 0.3: A store gift card is useful if the giver does not know which console the giftee prefers.
  Fact 0.4: A store gift card lets the giftee choose accessories and games.
Sentence 1: Luckily, we’ve got six recommendations, ranging from modern Nintendo classics (that you can’t play on any non-Nintendo console) to indie games that are perfect for the Switch.
  Fact 1.0: The authors have six recommendations.
  Fact 1.1: The recommendations range from modern Nintendo classics.
  Fact 1.2: The modern Nintendo classics cannot be played on any non-Nintendo console.
  Fact 1.3: The recommendations also include indie games that are perfect for the Switch.

Retrieved items:
<item 1>
The best portable chargers for your gear (Polygon, 2023-11-17T13:10:12+00:00)
If you buy something from a Polygon link, Vox Media may earn a commission. See our ethics statement .

Your time — and money — is precious. Polygon’s What to Buy has rounded up the best in gaming hardware, entertainment, tabletop, merch, and toys, and how to get
them for the best value, so you spend less time shopping and more time enjoying.

A power bank, also commonly referred to as a portable charger, is an essential purchase for anyone who’s on the go with a phone, tablet, or a gaming handheld
like a Nintendo Switch or a Steam Deck. It lets you recharge your precious gadgets one or more times via a USB connection, so you can keep talking, texting, or
gaming throughout the day.

Power banks range in price depending on a few factors: how compact it is, what kind of ports it has, how much battery capacity it contains (typically measured
in mAh), and how quickly it can recharge your devices.
</item 1>

<item 2>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
But dancing through the game’s levels is even more fun with a friend, even if having someone else there doesn’t necessarily make it easier. You both still have
to stay on beat!

If you’ve ever wanted an escape room experience but in a video game, Escape Academy absolutely scratches that itch. Up to two couch co-op players can go to this
school for puzzle enthusiasts. Players find solutions and crack codes to avoid legitimately perilous fates — like a tower flooding with water as you climb.
Hints (and red herrings) are everywhere. Are you smart enough to escape each room?

For two or more players

Super Mario Bros. has always been one of Nintendo’s most beloved franchises, and Wonder is another banger. Super Mario Bros. Wonder brings together so many
delightful ideas: platforming shenanigans, silly power-ups, and lots of map secrets. The best part? Four people can play local multiplayer, picking from so many
classic characters: Mario, Luigi, Princess Peach, Princess Daisy, Toad, Toadette, and more.
</item 2>

<item 3>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
When we award the Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth
fitting into your schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .

But, if you’re curious about the “Wonder” — if you’re not too precious about video game tradition — you can find within each Wonder stage a Wonder Seed, a
Mario-sized ball of botany that morphs the environment into something indeed quite wonderful. Like a musical number.

To choose wonder is to flood the atmosphere with lava-lamp plasma, send gravity into convulsions, or transform your hero into any variety of creatures — or even
inanimate objects. As my stoned college roommate once postulated while ripping an apple bong: “You always see the scenery, but have you ever wanted to be the
scenery?” Reader, he dreamt so we could live. For a moment, Mario gets to be the background.

The brilliance of Super Mario Bros.
</item 3>

<item 4>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
Again, you can do that by clicking the “Add a Game” option on the bottom left corner in the Steam client.

“This is a very solid, unassuming but beautifully engineered pad, with Nintendo’s typically great ergonomics and switchgear. The D-pad is one of the best out
there, and those lovely, fat, responsive face buttons will give you SNES flashbacks in a good way” —Oli Welsh

Alternatively, if you don’t want to use Steam to play your games, relying on DS4Windows and its bevy of drivers is a free yet slightly advanced way to make
Windows recognize your Switch Pro wireless controller. Of course, that $19.99 8BitDo USB Adapter 2 that I keep referencing can come in handy here, too. After
plugging it into your PC and tethering wirelessly to it, you’re good to go — no fussing with apps required.

The Switch Pro controller is, unsurprisingly, a fantastic Switch controller.
</item 4>

<item 5>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
There are frankly too many deals for us to list them all here, but some highlights for PlayStation and Xbox owners include Assassin's Creed Mirage and the
dramatic action-RPG Final Fantasy XVI for $40 each, God of War Ragnarök for $35, Gran Turismo 7 for $30, the rhythm action game Hi-Fi Rush for $22, Marvel's
Spider-Man: Miles Morales and Horizon Forbidden West for $20 each and Halo: The Master Chief Collection for $10. Many of those make our lists of the best PS5
games and best Xbox games.

On the Switch side, the turn-based strategy game Mario + Rabbids Sparks of Hope is on sale for $15, Xenoblade Chronicles 3 and Luigi's Mansion 3 are each down
to $40 and the excellent 2D platformer Donkey Kong Country: Tropical Freeze is down to a new low of $30. There are plenty more games on sale beyond those, and
we expect to see more PC game deals over the course of the week.
</item 5>

<item 6>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Yes, but its hydrating powers are well known. If you’ve got a skincare aficionado in your life, trust me, they’ll thank you.

is viral all over skincare TikTok and discounted to a mere $13.99. Is it a lil’ icky? Yes, but its hydrating powers are well known. If you’ve got a skincare
aficionado in your life, trust me, they’ll thank you. Hasbro’s Jenga: Super Mario Edition is selling for $14.99 ($7 off) at Amazon. The unique twist on the
classic block building game has you trying to scale the tower as Mario, Luigi, Peach, and Toad to defeat Bowser.

Verge merch Black Friday sale $ 21 $ 30 30 % off $ 21 $ 21 $ 30 30 % off Our merch store is running a Black Friday / Cyber Monday sale with 30 percent discounts
on all shirt designs, 40 percent off on mugs, and more.
</item 6>

<item 7>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
More precisely, I love when strategy developers can put their pens down, throw their hands up, and admit that the stories unfolding in the player’s head will
almost always be more powerful than anything they could write. Fire Emblem Engage is one of the foremost proponents of this idea. It hurls an excess of
characters, weapons, battle scenarios, and stat-boosting abilities at you, leaving the door open for you to observe character interactions on the battlefield
and create the resulting fanfiction in your head. Its actual script is a quagmire of nonsensical JRPG tropes, and each cutscene is more skippable than the next.
But if you’re looking for an excellent turn-based tactics game that gets out of the player’s way, you can do a whole lot worse than Fire Emblem Engage. —M.
Mahardy

38. Pizza Tower

Developer: Tour De Pizza

Where to play: Windows PC

Pizza Tower is a perfect object, and fully committed to its vision.
</item 7>

<item 8>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Much like humanity itself? —ML

23. Paranormasight: The Seven Mysteries of Honjo

Developer: Square Enix

Where to play: Android, iOS, Nintendo Switch, and Windows PC

Square Enix has plenty of mega-franchises to fill its time (and its coffers). This year, we have new entries for Octopath Traveler and Final Fantasy, along with
new Dragon Quest and Kingdom Hearts games in the not-so-distant future. Dayenu!

And yet, the publisher can’t help itself from bombarding us with surprising, interesting, sometimes great, often good-enough experiments. In 2022, we got an
English-language remake of lost gem Live A Live, the surprisingly enjoyable tactical RPG DioField Chronicle, a bonkers Final Fantasy spinoff featuring the
musical stylings of Limp Bizkit, and a pair of oddball card games lathered in lore from gaming’s best weirdo.
</item 8>

<item 9>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It is one of the most memorable puzzle games I’ve ever played. —AD

Related Cocoon is impossibly good

5. Pikmin 4

Developers: Nintendo EPD, Eighting

Where to play: Nintendo Switch

Pikmin 4 is like the perfect amalgamation of Pikmin games. There are fun mini-dungeon caverns, but they’re not filled with terrible bomb traps. There’s new
types of Pikmin, but not at the cost of getting rid of the old ones. And there’s a dog now, and he helps corral the Pikmin and make operations run even more
efficiently.

The entirety of the game is a whimsical joy to play. Even as I completed every Dandori Challenge (which actually got pretty damn hard!) and collected every
item, it never became a drag or a grind. It actually might be impossible to be angry while playing this game.
</item 9>

<item 10>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
We’re coming up for air from our coverage of The Game Awards to loop our readers in on some of the best deals happening this weekend. If you’re looking to
experience some of the winners from the 2023 Game Awards for yourself, you can find discounts on a variety of titles on Steam. Some other highlights you might
want to check out include a sitewide sale on Blu-Rays from The Criterion Collection, and the Xbox Series X matching its Black Friday price on Walmart and
Amazon.

As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the
best-selling products that have made a recent appearance on our site.

The best gaming deals this week

Steam is discounting many contenders from the 2023 Game Awards and winners from the past nine years.
</item 10>

<item 11>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
There’s also lots of power-ups and critters to turn into, courtesy of partner character Cappy — you get to play as a T-Rex in a segment of the game — and hidden
collectibles for the exploration inclined. Collect Power Moons and save the day. The world is your oyster.

Acclaimed indie games perfect for the Switch’s portability

With so many celebrated indie games, it can be hard to know which platform is the best to play them on. Here are three of our absolute favorites for the Switch.

Hades

In Hades, you play as Zagreus, prince of the underworld, fighting your way out of hell and onto the surface in this truly excellent roguelite. It’s got a
fantastic, full cast of gods who give you various powers you can mix and match during the course of each run. But these deities are just one of many lovable,
complicated, and extremely hot characters you meet along the way, as Zagreus’ story unfolds.
</item 11>

<item 12>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
Your time — and money — is precious. Polygon’s What to Buy has rounded up the best in gaming hardware, entertainment, tabletop, merch, and toys, and how to get
them for the best value, so you spend less time shopping and more time enjoying.

Finding the best controller for playing PC games is a more personal journey than it sounds. It’s got to be comfortable to use, with every button, stick, and
trigger easily in reach. It’s also important that you’re getting the features you want. For example, those might include easy setup on PC, good battery life,
multi-platform compatibility, and accessibility options, like the ability to remap buttons and adjust stick or trigger sensitivity.

At Polygon, we play games on a lot of consoles and platforms — both new and old. Our staff has a wide variety of preferences and needs. We’ve come together to
share our favorite PC-ready controllers.

Microsoft Xbox controller

On the Polygon team, the Xbox controller got the highest number of endorsements of any controller.
</item 12>

<item 13>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
Also, the PS5’s interface for the Edge is intuitive, and it makes remapping controls and setting schemes the breeze that it should be.

While the Edge is compatible on PC, Sony and Steam haven’t developed drivers that let gamers take full advantage of its back paddles and swappable control
schemes.

Nintendo Switch Pro controller

The Switch Pro controller is another staff favorite. If it’s a great Nintendo Switch and PC controller you’re after, this is the pinnacle in terms of comfort,
durability, battery life, and other Switch-specific extras, but we’ll get to those a little later.

The Switch Pro controller can be used to play PC games. But like the DualSense, it’s not a plug-and-play affair unless you literally plug it in via USB. To use
it wirelessly, running Steam can help you out, as it officially supports the Switch Pro controller. Adding non-Steam games to your Steam library is a clever way
to ensure compatibility for games that support controllers.
</item 13>

<item 14>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Subscribers also get discounts on select digital books.

is perfect. For $5.99 a month, they’ll be able to enjoy over 45,000 comics and graphic novels, not to mention more than 2,400 manga titles from their phone or
tablet. Subscribers also get discounts on select digital books. You can also gift a Book of the Month membership , which currently starts at $59.99 for a
three-book plan. The company curates a small selection of five to seven bestsellers and classics for members every month, making it easy to quickly choose
something to read.

, which currently starts at $59.99 for a three-book plan. The company curates a small selection of five to seven bestsellers and classics for members every
month, making it easy to quickly choose something to read. If your giftee prefers to pick up books from brick-and-mortar bookstores, a gift card to Barnes &
Noble (Barnes & Noble, Amazon, or Best Buy) might be a good idea.
</item 14>

<item 15>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
While both of them are masterful accomplishments — putting Link in an open world, and reimagining the scope of what is possible in exploration and puzzling —
we’ve gone with Breath of the Wild as the starting point, because it’s where this iteration of Link’s story kicks off (and because it’s extremely accessible to
newcomers). It has all of the joy of exploration on a vast map, as Link can climb and glide all over, without mechanics introduced in the sequel that can be
overwhelming (as well as expansive).

Animal Crossing: New Horizons

Animal Crossing games have long been loved for their chill farming sim vibes and adorable villagers, but Animal Crossing: New Horizons perfected the genre.
Great for newcomers to consoles and veterans of the genre alike, the game sticks you on an island where you get to design a cute house, harvest materials, catch
bugs and fish, and court animal villagers.
</item 15>

<item 16>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 16>

<item 17>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—Mike Mahardy

How the Polygon top 50 list works

Over the past few weeks, the Polygon staff voted, championed, debated, and ultimately threw up its hands and marveled at the list of mammoths, curiosities,
puzzle boxes, and black holes that is our top 50 games of 2023. Any video games that were released in 2023, received substantial updates in 2023, or achieved
renewed cultural relevance in 2023 were eligible for this list. Last year, the cutoff for consideration was Nov. 30. (You’ll notice a certain Firaxis Games
joint fairly high up our list.) This year, the cutoff was the same. Should we be thoroughly enamored with Warhammer 40,000: Rogue Trader or Avatar: Frontiers of
Pandora, we’ll make sure they’re considered for next year’s top 50.

Top 50

50. Mr. Sun’s Hatbox

Developer: Kenny Sun

Where to play: Nintendo Switch and Windows PC

Mr.
</item 17>

<item 18>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
This Switch remaster includes both Portal and Portal 2, seminal games well worth the revisit. You’ll explore and solve puzzles by using a portal gun;
experimenting within the game’s physics is even more fun with a friend in tow. (Plus, when playing local co-op, the number of portals that can be placed is
doubled.)

Congrats, you are the new CEO of a large corporation, and your wisdom is required to help employees stay on task. Good Job! has a lot in common with Untitled
Goose Game. In this isometric game, you’ll be given a list of tasks — like bringing a projector into the conference room. But no one said you couldn’t do it by
launching it like a projectile through the window.

This Wii U game’s Switch port is full of charm. Play together in local co-op as Captain Toad and Toadette, and explore and solve your way through a series of
bite-size puzzles.
</item 18>

<item 19>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Metroid Dread $ 40 $ 60 33 % off $ 40 $ 40 $ 60 33 % off Metroid Dread is the fifth mainline entry in Nintendo’s storied franchise. The 2D side-scroller is a
direct sequel to Metroid Fusion, a Game Boy Advance title from 2002. Read our review. $40 at Amazon (digital)

Cuphead (Nintendo Switch) $ 28 $ 40 30 % off $ 28 $ 28 $ 40 30 % off Inspired by the animated cartoons of the 1930s, Cuphead is a platformer and bullet-hell
game with a stylish nod to old cartoons. It’s also an unforgiving platformer with a high skill ceiling and little room for error. The Nintendo Switch cartridge
version includes the Delicious Last Course DLC expansion, adding Ms. Chalice as a playable character.
</item 19>

<item 20>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
At its best, you really can feel the Force around you. —CA

31. Connections

Developer: The New York Times

Where to play: Android, browser, and iOS

After the acquisition of viral hit Wordle, The New York Times’ Crossword ecosystem leveled up to full-fledged attention competitor — NYT is a media company with
a gaming platform. And its staff of puzzle writers and editors are not stooping to mind-numbing mobile content to keep the expansion going. Connections, its
latest title to pair well with morning coffee, is one of the year’s best games.

Connections offers you a grid of 16 words and a mission: Detect the common threads between four different sets of words without embarrassing yourself. The
grouping logic ranges from simple (“animals”) to silly (“synonyms for farting”) to sneaky (“countries when the letter ‘A’ is added”).
</item 20>

<item 21>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
That's a $30 discount. Both the USB-C and Lightning models are on sale; the latter is compatible with Apple's iPhone 15 series as well as numerous Android
phones. We gave the Backbone a positive review last year, and we recommend it in our guide to the best gaming handhelds: It's more cramped than a traditional
gamepad, naturally, but it has all the requisite buttons to play modern games, it's extremely easy to set up and it works well for remote streaming from your
console or PC. If nothing else, it's a much better value than the PlayStation Portal.

PlayStation, Xbox and Switch video game sales

If you're all set on the hardware front, a truckload of PlayStation 5, Xbox Series X/S and Nintendo Switch games have dropped in price for Black Friday too.
Both Sony and Microsoft have rolled out holiday sales on their respective digital storefronts, while a number of physical games are down to new lows at Amazon,
Best Buy and others.
</item 21>

<item 22>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $119.99 Amazon Best Buy

8BitDo SN30 Pro (Special Edition) The 8BitDo SN30 is more than a small controller best suited for tiny hands. It also oozes nostalgic vibes to make you feel a
bit of what mom and dad did while playing the original SNES — albeit, with modern games on PC or the Nintendo Switch. What’s more, its see-through color schemes
are sure to entice just about everyone, regardless of what year you were born.

Price: $44.99+ Amazon Walmart 8BitDo

Nintendo Switch Lite (Isabelle’s Aloha Edition) The Steam Deck may have ushered in a new era of handheld gaming, but it’s a bit pricey and overbearing for a
child. That said, there’s still no substitute for the simplicity of Nintendo’s Switch Lite and its travel-friendly 5.5-inch display.
</item 22>

<item 23>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—CA

Related Viewfinder is puzzle game heaven

24. Humanity

Developer: tha

Where to play: PlayStation 4, PlayStation 5, and Windows PC

Humanity looks like a modern art project, recalls memories of early PlayStation oddity, and comes (in part) from the team behind game of the future Rez
Infinite. But its most impressive feat is the way it gradually shifts genres, starting as a classic puzzle game, then taking on tower defense and shoot-’em-up
traits as it evolves into an all-out war. Think Braveheart, with a shiba inu general leading a troop of faceless, brainless low-polygon figures against a group
of angry, lightsaber-wielding, even lower-polygon foes. It’s the kind of design subtlety that stays in its lane yet builds on you, and before you realize it,
ends very differently than it began. Much like humanity itself? —ML

23.
</item 23>

<item 24>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It really shouldn’t work; I can’t imagine another game where all these disparate ideas coalesce so seamlessly. But Dave the Diver would feel less complete
without any one of them. It makes for such a compelling loop, and a consistent advancement of the game’s story, that I kept finding myself in that “one more
day” mindset, eager to jump back into the ocean for one more go. —N. Carpenter

Related Management sim Dave the Diver is a delicate balancing act of absurdity and silliness

11. Resident Evil 4 Remake

Developer: Capcom

Where to play: PlayStation 4, PlayStation 5, Windows PC, and Xbox Series X

It turns out, Capcom is good at remaking games.

The original Resident Evil remake all but set the bar for the format in 2002, with sleeker controls, more nuanced graphical details, and whole new areas to
explore in the iconic Spencer Mansion. The Resident Evil 2 remake changed the entire perspective of its source material without sacrificing the focus on horror
and survival.
</item 24>

<item 25>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Like everything else in the Flower Kingdom, a few enemies shift and change in bizarre ways when the Wonder Flower is activated, like Hoppo, the bouncy, round
hippo equivalent that grows in size to create chaos in one of Super Mario Bros. Wonder’s many mesmerizing levels.

All of this weirdness, combined with Nintendo’s platforming expertise, makes Super Mario Bros. Wonder an entrancing romp alone, with friends, or with strangers
online. This is the freshest Mario has felt in decades, and it bodes well for the iconic plumber’s 2D future. —N. Carpenter

3. Alan Wake 2

Developer: Remedy Entertainment

Where to play: PlayStation 5, Windows PC, and Xbox Series X

There’s a body in the forest with a hole in its chest. The forest, like the body, is also missing its heart, and a woman must find both. In each, there are
pages. This is a story, broken into pieces, we learn.
</item 25>

<item 26>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Amazon’s fall Prime Day event is underway. For more deals we recommend across all categories, check out our full roundup here.

Amazon Prime Day is one of the best times of the year to save on a wide variety of video games. Titles released in the last few months are getting some decent
discounts (which still beats paying full price), and many older games from the last few years fall to their best bargain-bin prices (which is great for stocking
up on those “Man, I’ve been meaning to get around to that one” games).

Related The best October Prime Day deals available on Day 2

Here, we’ll go over all the best gaming deals we can scrounge up during Prime Big Deal Days across PlayStation 5, PS4, Xbox Series X / S, Nintendo Switch, and
PC. We’re also on the lookout for hardware deals on things like controllers, streaming peripherals, and the consoles themselves.
</item 26>

<item 27>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$30 at Amazon (physical)

Mario + Rabbids Sparks of Hope $ 30 $ 60 50 % off $ 30 $ 30 $ 60 50 % off Mario + Rabbids Sparks of Hope is an excellent turn-based strategy game that pairs
classic Mario characters with the chaotic Rabbids for an encore performance. $30 at Amazon

Mario Golf: Super Rush on the Switch is selling for $39.99 ($20 off) in either physical cartridge or digital form at Amazon.

on the Switch is selling for $39.99 ($20 off) in either physical cartridge or digital form at Amazon. Super Mario Maker 2 for the Nintendo Switch is also $39.99
($20 off) at Amazon for the physical or digital versions. Enjoy some of the most punishing Mario levels in existence (care of the vibrant community’s
user-created stages) for the lowest price around.
</item 27>

<item 28>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
Time passes as it does in real life, so the game paces itself perfectly for daily engagement with tasks to accomplish — and fees to pay Tom Nook, the raccoon
that lends you all of your supplies and lodging.

Even more fun, you can visit other friends’ islands. So if you’ve got friends who also have the game on Switch, they can give you a tour, and lend you a hand in
the form of gifting bells or other items.

Super Mario Odyssey

In a sea of truly excellent Mario games, Super Mario Odyssey stands out as the choice for the Switch. This game was released specifically with this console in
mind, and it perfectly mixes classic, whimsical Mario platforming with the expansiveness of a large world. You get to run around tons of different maps — this
notably includes my favorite metropolitan area in any Switch game, New Donk City — some of which reference past installments of the franchise.
</item 28>

<item 29>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
The Lego games are always a great laugh, and they have reliable couch co-op modes (see also: Lego Marvel Super Heroes 2). They’re accessible, family-friendly,
and give a silly spin to some of the most recognizable films of our time. The Skywalker Saga is no different, with Lego versions of a whopping nine movies from
the behemoth franchise and 200-plus minifigs to unlock.

A silly collaboration between Nintendo and Ubisoft became one of the sleeper hits of its release year. This squad tactics game pairs Mario and friends with
their own doppelganger Rabbids against a veritable sea of evil Rabbids. While local co-op is limited to five specific challenges — so we wouldn’t recommend
buying it specifically for co-op play alone — these levels are especially fun. Working together changes the tactical dynamics.

Crypt of the Necrodancer is the perfect combination of dungeon crawler and rhythm game — with some sweet tunes, to enliven the whole experience.
</item 29>

<item 30>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
If you’re searching for that classic Super Mario feeling in a modern 3D world, look no further. (Or if you’ve always wanted to play as Mario in a cat suit.)
Play as Mario, Luigi, Peach, or Toad — each of them has a slightly different perk. Luigi can get a bit more air in his jump, while Toad is a bit faster.

The Mario Party series reigns supreme as a family-friendly, chill party time. In this board game-style title, players pick their favorite Nintendo character and
then roll the dice to land on a spot on the board. Players compete in minigames, including a baseball-bat-swinging rhythm game, rowboat race, snow catching, and
so many more.

Wii Sports’ legacy will never be forgotten (nor will its banging soundtrack). Nintendo Switch Sports gracefully takes up the mantle of its predecessor, along
with many of the same classic sports, like bowling, golf, and tennis.
</item 30>

<item 31>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—Ana Diaz

49. Lies of P

Developer: Neowiz Games

Where to play: Mac, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

Yes, Lies of P is a Dark Souls mixed with Pinocchio, and that’s a questionable elevator pitch from the outset.

In the years leading up to Lies of P, “Pinocchiosouls” was more of a running joke than anything — this profane idea that you can take any world and slap some
Dark Souls into it to get people mildly interested. But once you’re in the game, eliminating bosses left and right with your sweet parry moves, you’ll quickly
find yourself entirely unbothered by how strange Lies of P initially seemed. And you’ll start telling your partner things like “I have to go back to Geppetto to
upgrade my puppet body” like it’s a perfectly normal task to assign yourself on a Tuesday afternoon.
</item 31>

<item 32>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
wasn’t consigned to the newcomers, though. Larian Studios, fresh off two years of early-access development and riding the reputation it had garnered from
Divinity: Original Sin 2, saw fit to release a role-playing game in which you can kill off nearly every main character the moment you meet them. Remedy
Entertainment — let’s be honest, this group has always been strange — made a sequel that’s equal parts horrifying, hilarious, fun, and fabulous. And Nintendo?
Well, Nintendo had another banner year. That’s no surprise. The real surprise? It finally let go, and let players toy with the digital molecules of its most
revered series. More on this below.

As the year comes to a close, it’s intoxicating to see developers of all sizes, in every genre, with every tier of budget, mining the depths of interactive
design, branching this way and that as they follow their respective veins of gold. They’re nowhere near the bottom of that particular expanse, of course — and
that’s a heartening thought.
</item 32>

<item 33>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
It was really and truly difficult to narrow it down to just six — there’s so much great stuff out there! — so if you’re looking for more recommendations,
definitely check out the 22 best Nintendo Switch games, 36 best couch co-op games for Nintendo Switch, and the best Nintendo Switch games for grown-ups.

The best classic Nintendo Switch games to play first

Nintendo is home to some of the most iconic gaming franchises, and a great place to start for any first time Switch owner is with these modern-day Zelda, Mario,
and Animal Crossing games. While it’s hard to pick just a handful from this wealth of options — not to mention other iconic Nintendo series — we’ve narrowed it
down to some of the platform’s absolute best.

The Legend of Zelda: Breath of the Wild

There are two standout Zelda games for the Switch that have gained the status of modern classic: Breath of the Wild and the sequel that came out this year, The
Legend of Zelda: Tears of the Kingdom.
</item 33>

<item 34>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And if you just enjoy a good yarn and have access to basically any screen and $15, then you’re a perfect mark too. It runs as well on console and PC as it does
on iOS and Android, so don’t fret about where you play, just do so and soon! Before Square Enix stops investing in all these oddities. —Chris Plante

22. Marvel’s Midnight Suns

Developer: Firaxis Games

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

[Ed. note: Marvel’s Midnight Suns was released in 2022, but it just barely missed the cutoff for our best video games of 2022 list, so it’s eligible for our
2023 awards.]

I know what you’re thinking: Another licensed Marvel game? Come on, right? But hear me out. I played Marvel’s Avengers, too, and this isn’t that.
</item 34>

<item 35>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
To survive after the Wii U, Nintendo had to bring together its console and handheld designers and create something unlike anything on the market, without
sacrificing what had gotten the company to that point. As the sun sets on the Switch, after an unprecedented run of success, along with arguably the best
entries in many of the company’s biggest franchises, we get Super Mario Bros. Wonder.

Like the Switch itself, Wonder is a collision between the traditional and the new. A game that’s the same as it ever was and nothing like Mario has ever been.

Super Mario Bros. Wonder will be released Oct. 20 on Nintendo Switch. The game was reviewed on Nintendo Switch using a pre-release download code provided by
Nintendo. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 35>

<item 36>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Clark

Related Pizza Tower is platformer paradise for Wario freaks

37. Subpar Pool

Developer: grapefrukt games

Where to play: Android, iOS, Nintendo Switch, and Windows PC

You can play this delightful physics puzzler — best described as dynamic minigolf on a pool table — on Switch or Steam if you want, but it’s most at home on
your phone. It’s an absolutely ideal mobile game: a reasonably priced paid app with no ads, in-app purchases, or subscription, playable in a spare three
minutes. Pocket adorable, smiling pool balls on tables adorned with conveyor belts, portals, and moving pockets, while challenging yourself with a host of
mix-and-match rulesets (balls that crack, split, or home in on you, a locked starting position, more balls, no guideline for bounces, etc.). Mobile gamers of
taste will recognize the work of grapefrukt, aka Martin Jonasson, Swedish developer of such elegant classics as Holedown, Twofold Inc., and Rymdkapsel.
</item 36>

<item 37>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Everything is filtered through the titular main character Tchia’s eyes, eyes with a special power that allows her to transform into any animals or objects in
her environment. Birds, dolphins, a camera, or rocks… It’s all an option for Tchia.

The game, while clearly inspired by The Legend of Zelda: Breath of the Wild, ends up standing on its own because of the innovative shapeshifting mechanics.
Tchia isn’t as technically polished as a Nintendo title with hundreds of developers; Awaceb has a team of roughly a dozen. Still, it’s hard to innovate in such
a ubiquitous genre, yet Awaceb has managed to do just that with Tchia, making it one of the best games so far this year. —Nicole Carpenter

47. Blasphemous 2

Developer: The Game Kitchen

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

Long gone are the days when the Metroidvania genre languished untouched for years on end.
</item 37>

<item 38>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Poetry for Neanderthals Good game is good. Fun time be had by all. Me think you enjoy. That may sound like word crimes, but it’s the gist of playing Poetry for
Neanderthals. Up to six players are tasked with getting their team to guess a word or phrase using only single-syllable words. And if you don’t, be prepared to
get whacked with an inflatable club.

Price: $19.99 Amazon Walmart Target

Disney Illusion Island (Nintendo Switch) Disney Illusion Island is a terrific intro to 2D side-scrolling “Metroidvania”-style games for kids. The art style is
cute and fun, you can play with up to three others in co-op mode, and if anyone is ever struggling and gets dangerously low on health, you can give them an
in-game hug to restore their vitality.
</item 38>

<item 39>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Perhaps you’ll even change the tower itself. —N. Clark

19. Metroid Prime Remastered

Developer: Retro Studios

Where to play: Nintendo Switch

Few games from 2002 hold up as well as Metroid Prime, and the remastered version of the game — which was surprise-dropped during February’s Nintendo Direct —
proves that Samus Aran’s first-person adventure is still worth experiencing, whether it’s for the first time or (in my case) the fourth.

Retro Studios’ take on one of sci-fi’s most famous intergalactic bounty hunters controversially took her out of the 2D puzzle-platformer realm that made her
famous (although Metroid Fusion also came out in 2002 — a gift for the 2D Metroid purists — which may also be why Fusion joined Nintendo Switch Online’s catalog
shortly after Prime Remastered was released). By placing the player inside Samus’ helmet, Metroid Prime recontextualized the bounty hunter’s relationship with
the hostile planets around her.
</item 39>

<item 40>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
The Switch Pro controller is, unsurprisingly, a fantastic Switch controller. Like the Joy-Cons, it supports motion controls, HD rumble for more subtle, accurate
jolts of haptic feedback in games, and amiibo connectivity to redeem in-game perks in several games, including the upcoming The Legend of Zelda: Tears of the
Kingdom.

This might seem small, but it stands out as being one of a few wireless Switch controllers in existence that can wake the console remotely by holding down its
home button. Many require you to manually turn on the console, which can be a minor annoyance.

8BitDo Ultimate 2.4g controller

8BitDo has released a lot of controllers in recent years, but the name for its Ultimate controller is fitting. It has many of the features from its best
gamepads, plus some extras that should settle any sticker shock associated with its $49.99 price.

For starters, its asymmetrical analog stick layout, overall shape, and face button labels should feel right at home for people who love the shape of the Xbox
controller.
</item 40>

<item 41>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
Many games are huge. Others are endless. Some are so exciting that they swallow our news feeds whole. That’s where Polygon’s What to Play comes in: We curate
the best, most innovative, and most intriguing games on every platform, so you can spend less time searching, and more time playing.

eCongrats, you are the owner of a Nintendo Switch! It’s a wonderful position to be in, as the console has a robust, delightful library of games. Plus you not
only get to play them on a television screen or monitor; you can also take the console with you wherever you need to go. And it doesn’t hurt that there are tons
of cute Joy-Con colors, a great pro controller, and lots of themed peripherals for fans of all stripes.

The hardest part is where to even start, in terms of sorting through your options. Luckily, we’ve got six recommendations, ranging from modern Nintendo classics
(that you can’t play on any non-Nintendo console) to indie games that are perfect for the Switch.
</item 41>

<item 42>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
Fighting sticks can be really pricey. Thankfully, this fighting stick for the Xbox and PC is a great yet affordable option for getting into fighting games. $75
at Woot

The top-selling stuff on Polygon this week

The best entertainment deals this week

If you’re a fan of The Legend of Vox Machina series on Prime Video, you can pick up a two-disc Limited Edition vinyl LP of the soundtrack for just $37.56 on
Amazon, its lowest price to date. The soundtrack is packaged in a full-color gatefold sleeve and even contains exclusive tracks not featured in the series.

We recommend a lot of vinyl during our weekend posts, so it seems fitting that we should point you toward a solid record player. The Victrola Revolution Go
record player is one of the more unique suggestions from our 2023 Holiday Gift Guide and is currently on sale for around $125 in a variety of striking colors.
</item 42>

<item 43>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is currently available via gift card at Amazon and
Walmart for $71.89 ($8 off).

. In addition to offering all the same benefits as the Switch Online membership, it also grants access to Game Boy Advance, Sega Genesis, and Nintendo 64 games,
as well as DLC content for some titles. Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is
currently available via gift card at Amazon and Walmart for $71.89 ($8 off). Alternatively, you could buy a gift card to a store like GameStop (Amazon,
GameStop), which is useful if you don’t know which console your giftee prefers or want to give them the option of buying accessories and games.

Gifts for the adventurers and globe-trotters

Is your giftee in dire need of a screen break?
</item 43>

<item 44>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
For instance, Amazon is offering some modest discounts on $50 Xbox Gift Cards, allowing you to pick up as many as you’d like for $45 each. Target has also
discounted three-month Game Pass Ultimate subscriptions to $44.99 (was $49.99), which allows you access a rotating library of excellent titles for the Xbox
Series X like Hi-Fi Rush, Cocoon, Venba, Starfield, and more.

The 8BitDo Arcade Stick for Xbox Series X is still available at Woot for $74.99, the best price yet for the $119.99 controller. This massive gamepad is a must
for fighting game fans, so whether you’ve recently picked up Street Fighter 6 or Mortal Kombat 1, or you’re looking forward to the launch of Tekken 8 in
February, now is the perfect time to pick up your new weapon of choice.

8BitDo arcade stick for Xbox $75

$120

38% off Prices taken at time of publishing. Fighting sticks can be really pricey.
</item 44>

<item 45>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Smash Bros. Ultimate was released way back in 2018, so it's hard to call this an amazing deal, but the game remains one of the console's best and still
typically retails between $50 and $60 on its own. The Switch Online sub, meanwhile, goes for $8. If you're late to the Switch bandwagon, you could do much worse
for a free pack-in game — but keep in mind that Nintendo is expected to unveil its next console at some point in 2024.

Backbone One

Photo by Mat Smith / Engadget Backbone One $70 $100 Save $30 Both the USB-C and Lightning versions of this recommended mobile game controller are 30 percent off
for Black Friday. For the former, that's an all-time low. $70 at Amazon

The Backbone One mobile game controller is down to $70 at Amazon, Target, Backbone's online store and other retailers. That's a $30 discount.
</item 45>

<item 46>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Nintendo Switch lovers, meanwhile, might enjoy an annual subscription to Nintendo Switch Online , which starts at $19.99 a year (Amazon, Best Buy, and
GameStop). The membership lets giftees play with more than 70 retro games released during the NES, SNES, and original Game Boy eras. They can also play online
with friends and access cloud saves.

, which starts at $19.99 a year (Amazon, Best Buy, and GameStop). The membership lets giftees play with more than 70 retro games released during the NES, SNES,
and original Game Boy eras. They can also play online with friends and access cloud saves. If you’re willing to fork out extra money, you can also buy an annual
Nintendo Switch Online + Expansion Pack subscription . In addition to offering all the same benefits as the Switch Online membership, it also grants access to
Game Boy Advance, Sega Genesis, and Nintendo 64 games, as well as DLC content for some titles.
</item 46>

<item 47>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
(It’s up.) Figuring out how to get there is another matter.

Even in games that prominently feature it, climbing is often functional, at best — whether it’s Link refusing to acknowledge handholds are a thing or Nathan
Drake snapping to ledges with a level of magnetism only thought possible at CERN.

Jusant is the first and only game I’ve played that gets it — that sees the inherent grace in the sport and portrays it on the screen, not as a means of getting
somewhere, but as the reason to go there in the first place. —Ari Notis

8. Marvel’s Spider-Man 2

Developer: Insomniac Games

Where to play: PlayStation 5

Marvel’s Spider-Man 2 builds on the successes of the first game, both narratively and in its immensely satisfying gameplay. The game’s story takes a familiar
Spider-Man narrative — that of friends turned foes — and adds new twists, building out compelling villains (and demanding ones) in the process.
</item 47>

<item 48>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
It also adds some new ones to the mix, like volleyball and chambara (a great complement to Wii Sports’ boxing). Just make sure you have enough space around you
so you don’t accidentally hit your television.

No multiplayer Nintendo Switch list would be complete without mentioning the most recent edition of 20-year series Mario Kart. Though the game came out in 2017,
it still reigns supreme, as far as kart racing goes — and it still gets new courses, like the recent addition of Mario Kart 7’s Rainbow Road.

Scramble with your friends to operate a spaceship hurtling through outer space. Each of you can only pilot one of the ship’s eight total control panels at any
given time. We hope you like your partners, because you’ll be shouting directions and trying not to lose it as you work together.

The premise is simple: Each of you is a piece of paper, and you can cut shapes out of one another in order to accomplish tasks. Some of these challenges involve
working together to create a specific shape.
</item 48>

<item 49>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
Many games are huge. Others are endless. Some are so exciting that they swallow our news feeds whole. That’s where Polygon’s What to Play comes in: We curate
the best, most innovative, and most intriguing games on every platform, so you can spend less time searching, and more time playing.

There’s a lot to love about the Nintendo Switch, not least of which is the abundance of titles with local multiplayer features, making it a great console for
game night with friends or a casual play session with a roommate. We’ve collected some of our favorite titles that allow for good old-fashioned local play.

It’s also my preferred play style, as the last few years have given me more excuses to stay in and try new games. Local multiplayer makes ass-kicking games much
more approachable, thanks to friends respawning my character. I also love building something together in real time, like a farm in Stardew Valley, or causing
communal chaos like with Untitled Goose Game’s treacherous honking.
</item 49>

<item 50>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
That’s a whole lot of four-player co-op arcade brawling for not a lot of money.

Consoles, controllers, and accessories

Hallmark’s Nintendo Entertainment System Console Ornament is on sale for $16.16 (about $4 off) at Amazon. The tiny NES replica has a little copy of the Super
Mario Bros. in it, and when you press its power button, it lights up and plays the classic Mario theme with sound effects.

Microsoft Xbox Series X $ 400 $ 500 20 % off $ 400 $ 400 $ 500 20 % off The Xbox Series X is Microsoft’s flagship console, serving as its most powerful (and
biggest) option. While the Series S is aimed at smooth 1440p performance and takes a disc-less approach, the $500 Series X is focused on fast 4K gameplay.
</item 50>
=== END ITEM id=37beed8ff2d04df8 ===
