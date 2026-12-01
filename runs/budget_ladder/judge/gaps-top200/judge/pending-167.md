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

=== ITEM id=4eb8079c11d9361f ===
Gold sentences and facts:
Sentence 0: Rangers also make a lot of choices during character creation (and leveling up) that determine how they play.
  Fact 0.0: Rangers make a lot of choices during character creation.
  Fact 0.1: Rangers make a lot of choices during leveling up.
  Fact 0.2: The choices Rangers make during character creation and leveling up determine how they play.
Sentence 1: During character creation, you must pick the otherworldy patron that you’ve decided to serve.
  Fact 1.0: During character creation, you must pick an otherworldly patron.
  Fact 1.1: The patron you must pick during character creation is the one you have decided to serve.

Retrieved items:
<item 1>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
Other companies with unions established in the past two years include Avalanche Studios, Anemone Hug, CD Projekt RED, Experis Game Solutions, Keywords Studios,
Sega of America, Tender Claws and Workinman Interactive.
</item 1>

<item 2>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
and is a general endgame guide capable of finding success in all activities. This guide assumes that you’re over level 50, have access to all 58 skill points,
and are making progress on your Paragon Boards. If you want more detailed information about the item affixes you want to look for on your gear, or why these
Legendary powers are great for your build, check out the original IcyVeins guide.

Best skill points for Double Swing Barbarian endgame build

This build utilizes Double Swing as its core skill. It also uses Steel Grasp, Ground Stomp, Iron Maelstrom, Charge, and Lunging Strike.

Since you need all 58 points for this build, the order you select these skills in doesn’t matter as long as you have the pre-requisite points in the earlier
Skill Tree tiers. Here is how you should spend your Skill Points for this build:

Lunging Strike / Enhanced Lunging Strike / Combat Lunging Strike

Double Swing (rank 1-5) / Enhanced Double Swing / Furious Double Swing

Endless
</item 2>

<item 3>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
Frost Nova (rank 2-3)

Best Enchantment setup for leveling

The Enchantment slot is key to a ton of your damage as a Sorcerer. You’ll gain two slots as you level, here’s which spell you want to put in each slot:

Level 15: Fireball

Level 30: Chain Lightning

Best Legendary Aspects for Sorcerer leveling build

When you first start your new character, complete these three dungeons first in order to collect their Aspects. Then place them on a piece of gear (ideally
jewelry, when possible). Just keep in mind that you should replace these Legendaries with new versions using the imprint system every few levels.
</item 3>

<item 4>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
It uses custom tarot cards and a whiteboard to track your character’s progress as they dare to shine a light on the chilling danger of a variety of potential
scenarios full of ghosts and other dark entities.

​The action is propelled through the use of the custom tarot cards — the Night Deck — which are filled with prompts that require the creative interaction of
players. Each round, players take turn as the director of the story and guide the narrative forward using the guidance of the cards to describe and draw each
room of the haunted house that they are exploring. The game encourages collaboration in determining the story’s direction and does a remarkable job of steering
the action forward without a single game master putting forth the often large amount of preparation that role-playing games usually require.

​As the game progresses, characters collect wounds and push past the terrors that await them and work together to resolve the mysteries at the root of each
horror. The solo mode of the game plays just as smoothly as the group experience, leaning on the prompts and player’s imagination to create a journal
documenting the character’s harrowing encounter.
</item 4>

<item 5>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
The most extreme negative outcomes for an acquired indie studio are, of course, layoffs and closures. We saw a lot of these in 2023.

Layoffs

The post-acquisition power dynamic is playing out in public and in real-time. It’s estimated that more than 9,000 people in video games were laid off this year
and the firings affected teams of all sizes. This is a crisis amount of cuts. In 2022, just 1,000 video game jobs were lost, according to layoffstracker.com.

The Embracer Group provides the clearest example of rampant, surprise layoffs in 2023. Embracer has spent the past few years acquiring prominent midsize
studios, including Gearbox Software (Borderlands), Crystal Dynamics (Tomb Raider), Eidos-Montreal (Deus Ex) and Square Enix Montreal (Deus Ex Go).
</item 5>

<item 6>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Playing Exquisite Biome feels a little bit like being David Attenborough on an alien planet.

With beautiful, evocative art and short, easy-to-parse rules, Exquisite Biome is my go-to “what if we made up some weird little guys and set them in motion for
an hour” game. And truly, what higher calling is there?

Fetch My Blade

Did you know you can play one of the best tabletop RPGs whenever you want, without any scheduling nightmares or unfeasible time commitments? You can when you
play Fetch My Blade, a solo journaling role-playing game created by Kelly Tran and Ethan Yen!

In Fetch My Blade, you role-play as a friendly or fierce dog of a retired legendary sword master. Create your character by choosing one of six dog breeds,
including shih tzu, corgi, mastiff, border collie, husky, and chihuahua, or select your own! Determine three truths about your master and aid them when a
mysterious stranger challenges them to a duel.
</item 6>

<item 7>
Diablo 4 season 2’s biggest draw is its quality-of-life updates (Polygon, 2023-10-04T20:01:00+00:00)
Shely told the panel that last season, players set a goal for themselves: Get to level 100. However, many players found that they were never able to hit that
milestone because XP gains were so slow. This change should allow more players to reach the level cap each season, allowing them to play with a truly maxed-out
build.

As for how players will spend their time at max level and where they’ll be able to earn some of the game’s most powerful items, enter the five new endgame
bosses: Grigoire The Galvanic Saint, the Echo of Varshan, The Beast in the Ice, the Dark Master, and the Echo of Duriel. Each boss has its own laundry list of
busy work for players to complete in order to unlock their encounter — such as completing Nightmare Dungeons above level 30 or completing Grim Favors — but they
also come with Unique rewards.
</item 7>

<item 8>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
For me, Project ECCO found that balance.

A story of time travel and cosmic horror, Project ECCO is easy to get into and relatively quick to play (three to 10 hours per game). Between the hundreds of
narrative prompts, unlocking various time travel “devices” (coins, dice, tarot cards, etc.), and the absolutely stunning layout, this is one of my favorite
TTRPGs, period.

Played in the pages of a yearly planner, Project ECCO hits every beat of a good time-travel story: time loops and timeline divergences, a shady and controlling
Time Travel Agency, and an unknowable cosmic Entity consuming spacetime. As you play, you (literally) burn through the days of your planner, creating an
artifact, marked and changed by the telling of your agent’s story.

For an example of gameplay and a masterfully produced actual play, listen to the Project ECCO miniseason of My First Dungeon with game designer Elliot Davis.
</item 8>

<item 9>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
Sorcerers are the magic-slinging wizards of Sanctuary in Diablo 4. But with each element they can harness bringing its own unique effect, it can be easy to get
overwhelmed when trying to design a Sorcerer build. That’s where we come in, with our suggestions of the best Sorcerer builds for Diablo 4 season 2.

Sorcerers are capable of harnessing lightning to deal with crowds, ice to keep the hordes at bay, and fire to burn the demons of hell. But they’re also able to
enchant their own spells with unique effects, intricately combining abilities for devastating results.

In this Diablo 4 guide, we’ve gathered and simplified the best Diablo 4 Sorcerer builds for season 2. If you need even more information on item affixes or other
more complex ideas, we’ve been sure to link out to the more detailed versions of these builds, as well as where to find their original creators.
</item 9>

<item 10>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
As we donned Samus’ suit and explored strange planets, aggressive alien lifeforms could now get right in our faces, forcing us to dodge, strafe, and roll (in
morph ball form, naturally) using all three dimensions. No longer would we sit back and watch as Samus dipped her toe into a pool of lava; in first-person, as
molten fire spread over our visor, we’d really feel the pressure to find that Varia Suit upgrade. And perhaps most importantly, from behind Samus’ visor, we
gained the ability to scan our enemies and environment, collecting and translating logs from the long-dead Chozo aliens who once inhabited these now-hostile
places.

The world of Prime is harsh and unrelenting. (Save points will, at times, be quite far from one another.) But it’s worth buckling down and pushing through the
pain points to discover this world’s secrets. —M. Myers

18.
</item 10>

<item 11>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
I suppose I knew this on some subconscious level, but Reichardt, as with so many of her films, helped me mine the epiphany from my brain or heart or wherever I
was keeping it. She knows that art, when created from that place of sincere intent, deserves compassion and respect — even if its creator is still a desperate,
self-conscious ball of anxiety. And now I know it too. —CP

9. Barbie

Director: Greta Gerwig

Cast: Margot Robbie, Ryan Gosling, Will Ferrell

Where to watch: Digital rental/purchase before streaming on Max

Any description of Barbie’s big themes (toxic masculinity, how Barbie branding affects young girls, women as playthings, the commodification of girl power)
makes it sound preachy and stilted. But writer-director Greta Gerwig and co-writer Noah Baumbach never hold still for long enough that viewers will feel like
they’re sitting through a Gender Studies 101 class.
</item 11>

<item 12>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I played Marvel’s Avengers, too, and this isn’t that. It might seem like it’s going to be at first, because Midnight Suns makes the grave error of introducing
Iron Man and Doctor Strange as its tutorial characters, and these two might just be the most irritating characters in the entire video game. (I have beaten the
game, so I am allowed to make this call.) You must press on and give Midnight Suns time to win you over. Because it has so, so much more to offer than it may
appear in its first few hours.

Picture the romance and humor of Fire Emblem: Three Houses, combined with the high-stakes tactical battles of XCOM 2 — that’s what Midnight Suns becomes in its
mid-game and endgame. It’s a card-based strategy game, and each hero has their own customizable deck. I started off favoring Captain Marvel, Magik, and Blade,
simply because their moves and hilarious dialogue kept me entertained, but I soon realized that every single character has something exciting or unexpected to
bring to the battlefront.
</item 12>

<item 13>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I’ve rolled for every character, grinded out all of said characters, 100%-ed the exploration, completed every quest — did all the stuff that would burn anyone
out. Honkai: Star Rail is Hoyoverse’s answer to the Genshin Impact burnout.

The slower-paced turn-based combat, the ability to auto-battle (if your teams are strong enough), and the smaller maps make it the perfect daily game for me to
funnel my interest into without feeling exhausted. The characters are fun, flashy, and easy to latch onto. Should I main the sneaky but elegant Kafka, who uses
damage-over-time skills to whittle her opponents away? Or should I use the brooding Blade, who unleashes huge attacks at the cost of his HP? Ah, I guess I’ll
let my wallet decide — it is a gacha game, after all. —JL

20.
</item 13>

<item 14>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
There are four main ideas that all Barbarian builds stem from:

Fury dumping (most popular in Diablo 4’s pre-season)

Weapon swapping

Bleed

Berserk

Fury dump builds make use of the Unbridled Rage Key Passive, which causes your Fury spenders to cost double the Fury but deal more than double the damage. These
kinds of builds obviously require very steady Fury generation, as it’s easy to starve yourself. Berserk builds that use the Unconstrained Key Passive are all
about keeping your Barbarian in the Berserk stage at all times, which nets you a hefty bonus. All Barbarian builds will likely use some skills that make them go
Berserk, the Unconstrained Key Passive just enhances the effect.

Bleed builds use the Gushing Wounds Key Passive to create a critical strike heavy build that’s great for whittling down groups of enemies with damage over time
and explosions. Weapon swapping builds offer what is almost certainly the most unique playstyle for Barbarians and takes advantage of the Walking Arsenal Key
Passive.
</item 14>

<item 15>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
For users, we don’t want them to be gated from having these custom experiences at their fingertips,” Cherry Park, director of product marketing at Discord, told
Engadget. “In terms of the way we architecture and build it, there are a couple of solutions. Some are easier, some are more difficult, and you're going to see
us experiment with a few of them over the next few quarters.”

Discord promised to share more about its efforts around app portability in the near future. In the meantime, Nitro subscribers will get a chance to test new
features before they become available to the public.

Update, October 20, 2023, 11:20 AM ET: This story has been updated to note that these feature are rolling out in the coming weeks, not this week as the post
originally said. We also removed a mention that Discord would automatically delete potentially sensitive content from strangers. This was originally part of a
briefing we received on the new features, but it was not included in the final release.
</item 15>

<item 16>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Granted, those upgrades are part of a monetization setup that gets a little heavy-handed, but if you’re patient, there’s plenty of game here for free. And
unlike in some of Niantic’s other games, the real-world elements don’t feel tacked on, with a design that blends almost perfectly with the company’s map tech,
allowing you to feel like you’re tracking monsters as you get outside and walk around. It all makes for a big step forward in fusing Niantic’s real-world tech
approach with combat and exploration mechanics that can stand up on their own. —Matt Leone

Related Monster Hunter Now is the most traditional Niantic game yet

28. Diablo 4

Developer: Blizzard Entertainment

Where to play: PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

With Diablo 4, Blizzard Entertainment set out to marry the frenetic action of Diablo 3, the deep RPG systems of Diablo 2, and the dark tone of the original
game.
</item 16>

<item 17>
Rogue Trader’s role-playing embraces the brutality and freedom of Warhammer 40K (Polygon, 2023-12-06T13:00:00+00:00)
Dogmatic choices exult the God-Emperor and loathe the mutant and the witch, the Heretical options pursue corruptive power, and the Ionoclast path is the closest
thing we have to modern-day “good guy” morality.

After the events of the tutorial, my beautiful voidship is run down and my staff is struggling. As the newly anointed Rogue Trader, I have to trek around the
various planets of the Koronus Expanse to get a new Navigator, fix my ship up, and avoid any major diplomatic incidents with the locals. My voidship is the size
of a modern city; I’m as much a governor as a captain, and I have to manage the ship, its cargo, and its many occupants.

In the process of getting back on my feet, I uncover a nefarious cult and a deep conspiracy. It’s not an easy job, but I’m blessed with a handful of companions
from the Imperium to help me out.
</item 17>

<item 18>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
So an age-old hero in a green tunic has to step in. We all know the beats — how could you possibly make that into anything new?

Tears of the Kingdom definitely didn’t seem like it was poised to make that happen: a sequel to one of the most popular Zelda games ever made, originally
conceived as DLC, and built on the same map. Yet, it is something else entirely. It’s not just that Breath of the Wild was a rough draft for Tears of the
Kingdom — it’s that the entire Zelda series was a collection of stepping stones that led in winding, influential pathways to this wacky, wonderful, and
thoroughly new world of Hyrule.

I mean, Ultrahand alone. Just absolutely slathering pieces of wood in what amounts to magical Gorilla Glue and watching in wonder as the game’s physics engine
roars to life in response.
</item 18>

<item 19>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—Pete Volk

Related Arcane is officially League of Legends canon now

41. Goodbye Volcano High

Developer: KO_OP

Where to play: PlayStation 4, PlayStation 5, and Windows PC

Goodbye Volcano High is a visual novel with rhythm game elements, and it takes place at the precipice of the end of the world. It’s centered on a group of
teenage dinosaurs entering their senior year of high school, a perfect balance between high school dramatics and the grim future of Earth, as a meteor rockets
toward the planet. Though the rhythm game elements can feel a bit finicky — and don’t seem to matter much, in terms of progressing the game — Goodbye Volcano
High’s music only adds to the dimensional, raw experience created by worker-owned studio KO_OP.

It’s rare to find a game that takes the teenage experience seriously, but Goodbye Volcano High does just that. It’s a time in your life where you feel so, so
much.
</item 19>

<item 20>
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
</item 20>

<item 21>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
A modern reboot of the classic TMNT origin story, Mutant Mayhem emphasizes the fact that everyone’s favorite anthropomorphic reptilian warriors are, well,
teenagers, with all the stupid, fun-loving shenanigans that come with being an adolescent. From the character designs and lighting to the action sequences and
soundtrack, everything in the film pops with its own unique oddball charm that breathes new life into a beloved franchise. Whether you’re new to the Teenage
Mutant Ninja Turtles or a longtime fan, TMNT: Mutant Mayhem is a certified banger. —TE

27. Dungeons & Dragons: Honor Among Thieves

Directors: Jonathan Goldstein, John Francis Daley

Cast: Chris Pine, Michelle Rodriguez, Justice Smith

Where to watch: Prime Video, Paramount Plus, MGM Plus, or for digital rental/purchase

Far from the definition of great, ambitious filmmaking, Honor Among Thieves is nevertheless a pretty perfect romp for fantasy fans, whether or not they know the
RPG or care about its rules.
</item 21>

<item 22>
Diablo 4 season 2’s biggest draw is its quality-of-life updates (Polygon, 2023-10-04T20:01:00+00:00)
The Echo of Duriel (who is level 100) will be the most difficult of the new bosses, but the reward will obviously be worth the struggle, considering he’s the
only way for players to farm Uber Uniques in Diablo 4. For players who have more in-game gold than time, Blizzard also confirmed in our interview that players
will be able to trade with one another to get the items needed to summon Duriel and the other bosses.

While these bosses are a form of milestone activity for players, Nightmare Dungeons will still exist as places to both farm for better items and push builds to
their limit. However, the dungeons are becoming much simpler and less grindy. The design team has reworked several Nightmare Dungeon affixes to make them less
obnoxious, and Nightmare Sigils now teleport players directly into the dungeon instead of to the door.
</item 22>

<item 23>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
refer to Northwar’s original guide.

Paragon Boards for Sorcerer Firewall build

The Paragon Board system is very complex, and you’ll want to carefully pair your Glyphs with specific boards for your class:

Starter Board / Reinforced Glyph Burning Instinct / Destruction Glyph Searing Heat / Adept Glyph Static Surge / Control Glyph Enchantment Master / Exploit

You should level your Glyphs to 15 in this specific order:

Destruction Control Adept Exploit Reinforced

You can path your own way through the Paragon Boards following these basic guidelines. However, for the best results, follow Northwar’s path exactly.

How to make a great Sorcerer build

Sorcerers are Diablo 4’s pure caster class, and use elemental magic to differentiate from the spells of the Druid and Necromancer. The Sorcerer has six Key
Passives, but only three elements, which is what you’ll base your build around:

Lightning

Fire

Ice

Lightning builds utilize Lightning skills to deal with large groups of enemies at once.
</item 23>

<item 24>
Rogue Trader’s role-playing embraces the brutality and freedom of Warhammer 40K (Polygon, 2023-12-06T13:00:00+00:00)
I can call on them to unlock doors or perform other environmental checks, but they come most in handy in combat.

When I meet opposition, it’s deeply satisfying to control my troops in a turn-based battle. Each fight takes place on a grid; it’s very similar to Baldur’s Gate
3 or even XCOM 2. Some positions provide cover, while others are out in the open. Friendly fire is also a very real concern. An arc of auto-fire from a bolter,
or a Navigator’s third eye opening, can harm friend as well as foe. My Rogue Trader is a sniper, and she would be lost without her Senechal taking the front
lines. There’s a lot of firepower at my disposal, and it’s mostly quite satisfying to use — even if I occasionally shred my poor Senechal with a devastating
AOE.

I can chat with the companions between battles, learning more about their pasts.
</item 24>

<item 25>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The gameplay didn’t just help me stick with the game, but instead allowed my excitement to bubble over every time I took on a new mission. —Ana Diaz

15. Cyberpunk 2077: Phantom Liberty

Developer: CD Projekt Red

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Like the best DLC, Phantom Liberty does as much to expand on the base game as it does to reframe it. Alongside the sweeping Patch 2.0, which revamped Cyberpunk
2077’s role-playing progression systems, improved its enemy AI, and course-corrected a litany of other details, Phantom Liberty also adds a whole new district
to the dystopian world of Night City, complete with its own spy-thriller storyline.

The resulting Cyberpunk 2077 is not an entirely different beast than the one that was released in 2020, but it is a more evolved one.
</item 25>

<item 26>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
It is up to you to go on a perilous quest of your own to retrieve your master’s fabled weapon in time for their final duel.

Throughout this transformational quest, you use three six-sided dice to resolve mechanics for racing against time, overcoming treacherous encounters, and
uncovering new truths about your master’s shrouded past. Embrace your inner doggy, buy this 17-page game, and begin your adventure today! Swiftly now — your
master’s fate is in your paws!

Home

Wesley “Nox” Crowe, aka Noxweiler Berf, creative director for Hunters Entertainment

Doug Levandowski and Yeonsoo Julian Kim’s Home drew me in immediately, and has been one of my most recommended tabletop role-playing games. If you know me or my
work, then the fact that it’s a horror game probably won’t come as much of a surprise. It’s a haunted house exploration simulator that can be played with a full
table of players or alone as a solo journaling experience.
</item 26>

<item 27>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
Women of all races (and the apparently genderless Gorons) are welcome in Gerudo Town, while men are prevented from entering by armed guard. In Breath of the
Wild, many still try their luck, with several characters’ whole personalities being a one-note joke about how it’s funny to watch men chase after women when
they wish to be left alone. But the Gerudo do not themselves police gender. Vilia, who can be read as a trans woman, is said to be welcomed in the city, and
Link is welcomed in when he dons their attire. He seems comfortable, if bashful, when he first puts on the clothes. Moreover, when Link reveals himself at the
city’s health-replenishing spa, the innkeeper Romah implores him to relax. “We’re all vai here,” she assures, using the fictional language’s word for “woman.”
Many more compliment Link’s appearance in strictly feminine terms.
</item 27>

<item 28>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
When making a Lightning build, you’ll end up using the Overflowing Energy Key Passive or the Vyr’s Master Key Passive, depending on if you’re in melee range or
not.

Ice builds specialize in slowing enemies down, making it easier to survive their attacks. Ice builds will take advantage of either the Avalanche Key Passive or
the Shatter Key Passive, depending on how much your build relies on crowd control

Fire builds are all about big explosions and burning your enemies. For these builds, you’ll typically use either the Combustion Key Passive for burning enemies
or the Esu’s Ferocity Key Passive for chunky critical strikes.

When making your own build for a Sorcerer, you’ll likely end up sticking to one element for your main damage sources. But that’s not the most important thing
you need to remember. Sorcerers die very, very easily in Diablo 4, and they have the weakest defensive stats by far — however, they can deal a massive amount of
damage when built correctly.
</item 28>

<item 29>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
It is not as much of a heroic power fantasy as D&D 5e or Pathfinder, but neither is it as minimalist as many old-school games. With fickle gods, mutating
magics, lucky scoundrels, and ferocious fighters, DCC feels like playing through a Bal-Sagoth or Eternal Champion song. It’s also easy to pick up if your group
has any experience with D&D’s third edition or Pathfinder. DCC rocks! Its focus on simple, impactful rules was a core design inspiration for the (almost
system-neutral) Survivalist’s Guide to Spelunking for 5e, a book I wrote with Douglas Niles and Stephen Yeardley. It warms my heart to know that DCC authors,
judges, and players use the book as well!

Dungeons & Dragons

Mike Haracz, corporate R&D chef and host of Heroes’ Feast

I’m lucky enough to be in the seventh year of a homebrew Dungeons & Dragons campaign, one I play with friends locally in the Chicagoland area.
</item 29>

<item 30>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The game is a remarkably inviting take on a genre not exactly known for being accessible. But Hi-Fi Rush does away with hardcore precision in exchange for
gameplay that always subtly nudges you back toward keeping in time. Failing to attack on a drum stroke doesn’t mean failing a fight; you just don’t get a combo
multiplier. And the musical score never gets jarring as a punishment; punchy notes always play in time with the rhythm, even if you hit a button at the wrong
time. The result is a game that evokes the thrill of feeling like you’re acing it and getting into a flow, no matter your skill level. —N. Clark

29. Monster Hunter Now

Developer: Niantic

Where to play: Android and iOS

While Niantic’s post-Pokémon Go track record hasn’t been the most consistent, Monster Hunter Now shows the company at its best, with a refined combat system,
simple matchmaking, great monster variety, and extensive character upgrades.
</item 30>

<item 31>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
(The Great Old One exclusive) Expeditious Retreat Gain Dash immediately and as a bonus action on each of your turns until this spell ends. Faerie Fire All
targets within the light turn visible, and Attack Rolls against them have advantage. (The Archfey exclusive) Hellish Rebuke React to your next attacker with
flames that deal 2-20 Fire damage. Hex Make your attacks deal an addition 1-6 Necrotic damage to the target and give it Disadvantage on an Ability of your
choosing. Protection from Evil and Good Protect an ally against the attacks and powers of aberrations, celestials, elementals, fey, fiends, and undead. Tasha's
Hideous Laughter Leave a creature Prone with laughter, without the ability to get up. (The Great Old One exclusive) Sleep Put creatures into a magical slumber.
Select targets up to a combined 24 hit points. (The Archfey exclusive) Witch Bolt Link yourself to a target with a bolt of lightning.
</item 31>

<item 32>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
The idea here is that you’re constantly swapping between your skills and weapons to give yourself massive damage buffs.

When making a build, you want to have one of these Key Passives in mind and choose your skills accordingly. Thankfully skills that share certain aspects (like
Bleed) are color-coded on the skill tree, and you can even use the in-game search function to find them all. Other Barbarian builds let you take advantage of
mechanics like Thorns or Shouts. But they still typically end with one of these Key Passives.

Looking for other Diablo 4 builds? We have explainers on the Sorcerer, Rogue, Druid, and Necromancer classes.
</item 32>

<item 33>
Diablo 4 season 2’s biggest draw is its quality-of-life updates (Polygon, 2023-10-04T20:01:00+00:00)
As for gems, these items will no longer take up bag space, as they’re now considered crafting materials. This change comes alongside a massive upgrade to the
Stash itself. Stashes now appear in more locations — including all minor towns with a Waypoint in them — and players can search their Stashes for specific items
and affixes.

These are just a handful of the major changes coming to Diablo 4 with Season of Blood. Shely and Piepiora told us that the focus on quality-of-life upgrades was
largely due to season 2 being the first season where they and the rest of the Diablo 4 team could really listen to feedback. Because of how close Season of the
Malignant launched after the release of Diablo 4 (just over a month), that season’s content was largely finished before players had really gotten to dive into
the action-RPG. However, with season 2, Blizzard has been able to react more to player feedback and finally create some sweeping, specific changes that players
have been requesting.
</item 33>

<item 34>
How to wake Art Cullagh and lift the Shadow Curse in Baldur’s Gate 3 (Polygon, 2023-12-19T18:16:57+00:00)
Make your way there.

In the town, near the Road to Baldur’s Gate Waypoint, you’ll find the House of Healing and the cemetery it’s connected to — not exactly a good pairing if you
want people to have faith in your hospital. Inside you’ll be directed to the operating theater and the “doctor” on staff.

Make your way into the large room at the back of the hospital and you’ll meet Malus Thorm and his crew of assistants. Thorm is an undead boss who is also a
“surgeon” torturing a patient. Talk to him enough and you’ll end up in some combat. Kill Thorm and his cronies and then loot his body once combat is over. He’ll
have a Battered Lute on his person. Take it and return to Art back in Last Light.

Locate and rescue Thaniel

With the Battered Lute in hand, walk up to Art and accept the prompt to play him a song.
</item 34>

<item 35>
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
</item 35>

<item 36>
Early impressions of Google’s Gemini aren’t great (TechCrunch, 2023-12-07T16:12:30+00:00)
This week, Google took the wraps off of Gemini, its new flagship generative AI model meant to power a range of products and services including Bard, Google’s
ChatGPT competitor. In blog posts and press materials, Google touted Gemini’s superior architecture and capabilities, claiming that the model meets or exceeds
the performance of other leading gen AI models like OpenAI’s GPT-4.

But the anecdotal evidence suggests otherwise.

A “lite” version of Gemini, Gemini Pro, began rolling out to Bard yesterday, and it didn’t take long before users began voicing their frustrations with it on X
(formerly Twitter).

The model fails to get basic facts right, like 2023 Oscar winners:

I'm extremely disappointed with Gemini Pro on Bard. It still give very, very bad results to questions that shouldn't be hard anymore with RAG. A simple question
like this with a simple answer like this, and it still got it WRONG.
</item 36>

<item 37>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
The Warlock is one of twelve classes in Baldur’s Gate 3. Warlocks are extreme knowledge-seekers who are willing to form a pact with otherwordly beings in order
to gain ancient secrets that’ll bolster their magical arsenal.

To deal with such powerful creatures, Warlocks need to have strong mental power. They need to be able to make a deal with the devil and survive. As such, their
primary ability score is Charisma.

There’s no single best class in Baldur’s Gate 3, and the game gives you as many opportunities for creative problem solving as it does for punching. Finding the
best class really just boils down to how you want to play. Even when playing solo, you’ll still manage the rest of your party, so you’ll get to experiment with
multiple classes at once.

Read on to find out everything you need to know about the Warlock class in Baldur’s Gate 3, and learn all about the best Warlock subclass, feats, and build.
</item 37>

<item 38>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Desperation

Tim Hutchings, game designer and academic

The best game I’ve played this year is a tie between Desperation by Jason Morningstar and Orestes’ Choice by Susanne Vejdemo. Desperation is a card-driven TTRPG
with a marvelous mechanic: Players draw a card with a bit of spoken text on it and then assign those words to one of the characters in play. It is so dang smart
and makes for rich yet tight storytelling as the cards force new contexts for the actions of the characters.

The game comes with two dark American Gothic-flavored scenarios: a starving Kansas town locked in a brutal winter and a cursed fishing boat lost in the north
Pacific. The faux woodcuts by Jabari Weathers and Brennen Reece are wonderful to look upon and convey the game’s tone as much as the flavorful card text.

My best game experience was Orestes’ Choice, a LARP by Susanne Vejdemo.
</item 38>

<item 39>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Here’s to 2024 being an even better D&D year for me.

Eating Oranges in the Shower

Sam Dunnewold, Dice Exploder podcast

The Golden Cobra challenge is always a deep well of exciting (and free!) new larps from the bleeding edge of the hobby. This year, like a song that’s stuck in
my head, I haven’t been able to stop thinking about Eating Oranges in the Shower by Hazel Anneke Dixon, a game about exactly what it sounds like. You play as
members of a group chat who discover the /r/ShowerOrange subreddit, a real community dedicated to the “liberating” act of eating an orange while taking a
shower. You each decide to try this out for yourself before returning to compare notes, and because it’s a LARP, you actually go do the thing.

This game is so strange and delightful, not to mention delicious. The principal act is compelling on its own. It feels forbidden somehow, even as it’s obviously
harmless.
</item 39>

<item 40>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
The best deals of the year were once known to occur during Black Friday and Cyber Monday, which in 2023 take place on Friday, Nov. 24, and Monday, Nov. 27,
respectively. Not anymore!

In 2023, the best Black Friday deals kicked off on Nov. 17 at Amazon, Best Buy, Walmart, and other retailers. Instead of hosting all of the doorbuster deals on
one day right after Thanksgiving, retailers see the value in maximizing the amount of time you have to shop for products before Black Friday. And I’ve gotta
say, it’s quite nice to not feel rushed while shopping.

In addition to presenting you with the best board game deals and price drops on gaming monitors, plus deals on SSDs and microSD cards, there are some bits of
info and wisdom I’ve organized into sections below that might help you feel more informed as you begin to shop for the holidays.
</item 40>

<item 41>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
And if the character shown wasn’t Link, then maybe it was a playable Zelda.

Nintendo would eventually address the speculation: Zelda producer Eiji Aonuma said that nothing so revolutionary as a woman was in the works, explaining that
changing Link’s gender would “mess with the balance of the Triforce,” while focusing instead on Zelda as a playable female character would leave Link with
nothing to do. “If we have princess Zelda as the main character who fights,” Aonuma asked, “then what is Link going to do?”

These assumptions and their casual misogyny reveal that particular kinds of gender are a priori to the very land and cosmos of Hyrule — that the Triforce both
represents and enshrines the subordination of women to men in the kingdom’s religion, and that courage and power must only be an essential trait of men. Many
fans have been disappointed in Zelda’s continued sidelining, while the developer has been content to give Zelda little to do in her eponymous games.
</item 41>

<item 42>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
Ring 2: Aspect of Limitless Rage

If you want to get into the nitty gritty of stat priorities, refer to AaronActionRPG’s original guide.

Paragon Boards for Double Swing Barbarian build

The Paragon Board system is very complex, and you’ll want to carefully pair your Glyphs with specific boards for your class:

Starter Board / Bloodfeeder Glyph Decimator / Ambidextrous Glyph Carnage / Might Glyph Flawless Technique / Ire Glyph Weapon Master / Territorial Glyph Bone
Breaker / Exploit Glyph Warbringer / Wrath Glyph

You should level your Glyphs to 15 in this specific order:

Exploit Territorial Ambidextrous Might Wrath Bloodfeeder Ire

You can path your own way through the Paragon Boards following these basic guidelines. However, for the best results, follow AaronActionRPG’s path exactly.

How to make a great Barbarian build

Barbarians are Diablo 4’s only pure melee class, with the other classes having hybrid builds for multiple ranges.
</item 42>

<item 43>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
If you don’t want to end up dead more often than not, make sure to invest heavily in defensive skills while making your way toward one of the six Key Passives
we listed above.

Looking for other Diablo 4 builds? We have explainers on the Barbarian, Rogue, Druid, and Necromancer classes.
</item 43>

<item 44>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Taught by the designer herself, I got to play this at Big Bad Con 2023 with two other strangers who quickly became co-collaborators in this tragic world we
built in under two hours that told a story of a legacy that wasn’t quite within reach. Impassioned and intriguing card-prompted questions along with focused,
intense moments of dice rolls that helped move the story along, What Dust Remains challenged me to discover, explore, and sit in moments of despair and
desperation and had the whole table contemplating what parts of us are we going to sacrifice to leave a legacy that would be bigger than we could ever be
behind.

The Wildsea

Earlier this year, I searched for the perfect system to kickstart my new actual-play campaign with three “must-haves” in mind: a vivid world, rich character
options, and simple but punchy rules. Through sheer accident (providence?), I stumbled upon The Wildsea by Felix Isaacs and Mythworks — and it was love at first
sight.
</item 44>

<item 45>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
2023

Aquaman and The Lost Kingdom: Dec. 20

Expect online fandom debates to go ballistic again as we get closer to the sequel to James Wan’s joyously goofy 2018 under-the-sea extravaganza, Aquaman. Jason
Momoa is back as the titular superhero/sea king, with Nicole Kidman returning as his mother, Atlanna. Ben Affleck is reprising his role as Bruce Wayne/Batman,
Patrick Wilson is back as undersea usurper Orm the Ocean Master, Yahya Abdul-Mateen II is back as the villain Black Manta, and Wan is back at the helm. But most
of the early noise about Aquaman and the Lost Kingdom has been about the return of Amber Heard as Aquaman’s love interest, Mera — after the long, contentious
legal battle between Heard and Johnny Depp, expect the lead-up conversation about this one to be noisy.

2024

Joker: Folie à Deux: Oct.
</item 45>

<item 46>
Diablo 4 season 2’s biggest draw is its quality-of-life updates (Polygon, 2023-10-04T20:01:00+00:00)
All of these changes, as well as the content for Season of Blood, will come to the game on Oct. 17, just a few weeks before fans are expecting Blizzard to
announce Diablo 4’s first expansion at BlizzCon 2023.
</item 46>

<item 47>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Add a compelling new roster of characters led by classics like Ryu, Zangief, and Chun-Li, and dazzling newcomers Marisa, Manon, and Kimberly, and it’s clear why
Street Fighter 6 is one of the best games of 2023, regardless of genre. —Michael McWhertor

Related Street Fighter 6 is the ultimate fighting game toolbox

6. Cocoon

Developer: Geometric Interactive

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

I think I’m still trying to wrap my head around Cocoon. On the surface, the game appears to have a relatively simple premise: You play as a buglike creature
that picks up and places glowing orbs to solve puzzles. However, this is where Cocoon hides its brilliant twist. Each orb functions like a world unto itself,
which you can explore, or from which you can extract a new power for your bug.
</item 47>

<item 48>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Best magic class for beginners: Warlock

Warlocks are casters that made a deal with a higher power for their magic. They play a lot like Sorcerers, but with a slight emphasis on more academic Skills
and fewer spells. Warlocks get Light Armor, so they’re a little less squishy than Sorcerers.

Like Sorcerers, you’ll pick your Warlock subclass during character creation. You’ll choose from The Fiend, The Great Old One, and The Archfey subclasses that
are all themed around where your magic comes from — and determine some of the spells you can use. The Fiend Warlocks get their magic from a demon-like fiend and
have hell-themed spells, the Great Old One is more Lovecraftian horror-themed, and the Archfey draws power from a powerful Fey being.

Great Old One is the best subclass for a Sorcerer. Consult our Sorcerer build guide for more details on why, and to see which skills and feats to pick.
</item 48>

<item 49>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
dealing X% of its damage to enemies

(Sunken Ruins dungeon in Scosglen) — Hammer of the Ancients quakes outwards, dealing X% of its damage to enemies Aspect of the Expectant (Underroot dungeon in
Scosglen) — Attacking enemies with a Basic Skill increases the damage of your next Core Skill cast by X% up to X%

(Underroot dungeon in Scosglen) — Attacking enemies with a Basic Skill increases the damage of your next Core Skill cast by X% up to X% Edgemaster’s Aspect
(Oldstones dungeon in Scosglen) — Skills deal X% increased damage based on Primary Resource when cast, receiving the maximum benefit while you have full Primary
Resource

Barbarian Season 2 endgame build — Double Swing

This build is based off of AaronActionRPG’s Double Swing Barbarian endgame guide at IcyVeins, and is a general endgame guide capable of finding success in all
activities.
</item 49>

<item 50>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
What difference does it make if something scores highly on some arbitrary rubric if it doesn’t resonate with the people in your community? And so I look at
year-end lists like these as a kind of menu, boards of fare that clever game masters can use to pick just the right flavor for a given table.

For me this year was all about reconnecting with the other dads in my neighborhood after years spent locked inside during the pandemic. I spun up a Discord that
we used to organize friendly games of Call of Duty’s DMZ mode, organized a few visits to the local brewery to catch up make new connections, and generally just
tried to get awkward, middle-aged men accustomed to seeing each other socially again. One night I decided to bust out Twilight: 2000, and it was an instant hit.

Twilight: 2000 is a game about surviving in the aftermath of a fictional nuclear conflict in the heart of Europe. It’s an alternate history where the Cold War
went hot, swallowing up an entire United States Marine division.
</item 50>

<item 51>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
The DC Extended Universe, as DC Comics’ movie and TV line was originally called, has gone through some major growing pains since it launched with Zack Snyder’s
Man of Steel in 2013. Looking for ways to compete with Marvel Comics’ massively popular Marvel Cinematic Universe, DC has repeatedly switched tracks and tactics
on the DCEU, sometimes steering toward a single interconnected universe, then backtracking into a more director-driven plan where movies like Todd Phillips’
Joker could be made without fitting into any specific previous continuity.

In 2023, the Snyderverse is coming to an end, slowly rolling to a halt with movies like Shazam! Fury of the Gods, The Flash, and Blue Beetle, all leading up to
the grand finale of Aquaman and the Lost Kingdom. Once the last bits of the DCEU make their way to theaters, it will be time to usher in a new era of DC movies.
</item 51>

<item 52>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
In this game, players embody wildsailors: swashbuckling adventurers who traverse a strange and vibrant world made of fantastical vegetation. The character
generation process encourages delightfully bizarre concepts like pinwolf-taming sharpshooters trapped in amber, omen-speaking moth chefs, or even collections of
a thousand spiders wearing skin suits. The mechanics are structured around a d6 dice pool system with bands of success that generate interesting outcomes no
matter what you roll.

The beautifully illustrated rulebook not only allowed me to add my own twists, but actively endorsed it, with multiple sections dedicated to alternate ways of
running encounters and ideas for creating your own unique lore. My players and I had an absolute BLAST playing The Wildsea both on and off stream, and we were
stoked (but not surprised!) when it won an Ennie this year. If you’re looking for a narratively focused game with an imaginative world and mechanics that
inspire cinematic play, then give The Wildsea a shot!
</item 52>

<item 53>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The whimsically illustrated rulebook lays out the tools by which you’ll lay bricks for your city, weaving together your ideas and your fellow players’ to
establish Landmarks, Residents, and Neighborhoods, all on a quest to find the city’s true names. It’s a beautifully simple game, guided by a Compass, which can
be anything — literally. It’s almost impossible for me to capture the magic of this game with words, because each session we played was so entirely unique, from
the verdant turtle-city in the sky we built out in stages to the haunted shell of a city we later used as our D&D setting. It’s a perfect game full stop, but
especially for those seeking to rekindle their creativity, or simply to sit down and create with friends.

Triangle Agency

“I laughed so hard my face hurt.”
</item 53>

<item 54>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
The deal guaranteed a pay raise, paid holidays and sick leave, and a copy of Starfield, the game they helped ship.

Bethesda Softworks

“We are now stronger at the bargaining table and are working to secure a fair contract for all workers — direct employees and contractors," ZeniMax union member
Chris Lusco said. "We are all a part of ZeniMax Studio’s success and we all deserve our fair share. We hope to set a new precedent for workers across Microsoft
and the entire gaming industry so that all workers, regardless of their employment status, are able to improve their working conditions through collective
bargaining."

Meanwhile, executives at Microsoft’s newest acquisition, Activision Blizzard, spent the past few years stalling internal unionization efforts. However, QA
employees at Raven Software, a subsidiary of Activision, successfully voted to unionize in May 2022. Microsoft has vowed to respect organization attempts now
that Activision-Blizzard-King is under its control.
</item 54>

<item 55>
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
</item 55>

<item 56>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
This is a story, broken into pieces, we learn. One that ended badly before. One that will likely end badly again. Will you still put it together?

Alan Wake 2 is full of words but few are in order. It is set in places of confused geography, full of people who don’t quite belong, in rooms that might be
different each time you enter them. Alan Wake 2 is wrong, and you must make it right, if you can.

Remedy Entertainment’s assured masterpiece is less about stories and more about dreams — the way they can slip from frightening to absurd at a moment’s notice,
about how we can get lost in them, learning from our experiences or succumbing to insecurities. How video games can mimic their shape, or lack thereof.

It is about repetition, and the way we find meaning in stories and people and places by returning to them over and over, wondering if we changed or they did.
</item 56>

<item 57>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
Barbarians are a relatively simple class in Diablo 4: They smash stuff. However, Diablo 4 is underscored by math that’s so complex that even the simple act of
smashing stuff becomes a dizzying equation. That’s where we come in, with our suggestions of the best Barbarian builds for Diablo 4 season 2.

Barbarians are big, muscular, and powerful. They excel at using Bleed to kill their enemies over time. And their unique weapon-swapping system means they get to
have more Legendary powers at their disposal than any other class.

In this Diablo 4 guide, we’ve gathered and simplified the best Diablo 4 Barbarian builds for season 2. If you need even more information on item affixes or
other more complex ideas, we’ve been sure to link out to the more detailed versions of these builds, as well as where to find their original creators.
</item 57>

<item 58>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
What does GPT mean in ChatGPT?

GPT stands for Generative Pre-Trained Transformer.

What’s the difference between ChatGPT and Bard?

Much like OpenAI’s ChatGPT, Bard is a chatbot that will answer questions in natural language. Google announced at its 2023 I/O event that it will soon be adding
multimodal content to Bard, meaning that it can deliver answers in more than just text, responses can give you rich visuals as well. Rich visuals mean pictures
for now, but later can include maps, charts and other items.

ChatGPT’s generative AI has had a longer lifespan and thus has been “learning” for a longer period of time than Bard.

What is the difference between ChatGPT and a chatbot?

A chatbot can be any software/system that holds dialogue with you/a person but doesn’t necessarily have to be AI-powered. For example, there are chatbots that
are rules-based in the sense that they’ll give canned responses to questions.
</item 58>

<item 59>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Like all great RPG supplements, The Monster Overhaul not only offers answers for these questions and more, it also teaches the reader how to continue answering
them long after these published tables and suggestions are exhausted. A monstrous achievement that should be on every GM’s shelf.

Bonus: Reach of the Roach God

Reach of the Roach God is the hardcover high-watermark of A Thousand Thousand Islands (ATTI), a series of zines, that presents a system-agnostic setting
inspired by the folklore of Southeast Asia. Odoyoq, the roach god, senses new ways it can insinuate itself into the lives of non-roachkind. The three schemes
are presented as both traditional adventures and as collections of facts — about the setting, about the people living there and their motivations, about the
desires of the god and the machinations of its agents. Events will quickly throw a small village, a monastery, and a necropolis into chaos. Two gazetteers and a
sourcebook on the roaches follow, giving the GM ample material to expand the campaign.
</item 59>

<item 60>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
Burrow’s End is a really fun season of Dimension 20. And I say fun because Aabria’s taking us to this wonderful Secret of NIMH, Watership Down — there’s a
certain subgenre. And we find in Dimension 20 that we have our most success when we get specific. It’s not just fantasy, it’s Game of Thrones meets Candyland.
It’s not just a mystery, it’s noir, or it’s Agatha Christie — which is actually two of the Side Quest seasons we’ve done, one of which Sam was a player in. It’s
about getting specific with the comparisons that you’re reaching out to and where you’re drawing inspiration from.

“Cute little critters” is a quite broad, fantastical storytelling genre — within that there’s a subgenre of perhaps the darkest and most grim stories ever told.
</item 60>

<item 61>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Best class for social interactions: Sorcerer

Sorcerers get their magic from within themselves. Sorcerers are the most flexible and varied in the spells they can use. Their primary Ability is Charisma, so
they’re also good at dialogue-heavy encounters out of combat. Sorcerers don’t get any armor, so you’ll have to keep them out of melee combat most of the time.

You’ll pick your Sorcerer subclass when you create your character from the Wild Magic, Draconic Bloodline, and Storm Sorcery subclasses. Wild Magic leans into
the chaotic and untamed nature of magic, Draconic Bloodline gives a dragon-based flavor to your magic, and Storm Sorcery lets you Fly whenever you cast a spell.

Draconic Bloodline is the best subclass for a Sorcerer. Consult our Sorcerer build guide for more details on why, and to see which skills and feats to pick.
</item 61>

<item 62>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
343 industries

These are just some of the biggest names in layoffs in 2023. Looking back on the carnage, it feels like a warning — as consolidation efforts increase, more game
studios will be controlled by just a handful of companies, and they’ll be vulnerable to moves like mass layoffs and closures. We’re laying the foundation for
the future of video games right now, and consolidation only makes the industry smaller and more generic, as accountants, investors and shareholders push for
low-risk concepts, rather than innovation and change.

What will rampant consolidation mean for all of these acquired studios in five years’ time? What will it mean when these teams aren’t shiny, new investments any
longer, and the people at the top are ready to get lean again? Remember that many of the shuttered studios listed above were purchased within the past three
years.

Being acquired is a cost-benefit analysis for smaller studios, where the benefits are immediate and the costs are potential. It’s easy to say that won’t happen
to us.
</item 62>

<item 63>
Diablo 4 season 2’s biggest draw is its quality-of-life updates (Polygon, 2023-10-04T20:01:00+00:00)
That’s Unique with a capital U.

Because the bosses each offer their own pool of Unique items, this process makes farming for that special helmet that much easier. Instead of running dungeons
and hoping the desired item drops, players can just gather all the materials, kill The Beast in the Ice, and then do it all again if they don’t get what they
wanted. The Echo of Duriel is perhaps the most interesting of the five, as Duriel has a chance to drop the ultimate, super-rare, uber Uniques that were
previously almost impossible to acquire. To compensate, players will need to kill the four other endgame bosses each time they want to face Duriel.

Blizzard’s designers didn’t build these bosses to be as tough as the ultimate Uber Lilith fight. However, these bosses will (hopefully) prove a challenge to
most players while still giving them a targeted way to farm some must-have items.
</item 63>

<item 64>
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
</item 64>

<item 65>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
The Boy and the Heron, for all its fantastical realms and magical happenings, follows the same ethos, constantly grounding itself in the feel of Miyazaki’s
style and knack for characters drawn into strange worlds. This time it’s 11-year-old Mahito, who’s bored and miserable after moving to the country following his
mother’s death in a World War II bombing. His grief has a touch familiar to those who have lived with it: bland and isolating. But the touch of Miyazaki’s work
is always deeper, and it’s not too long before an errant heron proves the veil between Mahito and his more vivid dream world is much thinner than he knew.

But no matter which side of the fantastic we’re on, The Boy and the Heron makes the texture of the world feel enthralling. Little details — a bandage loosening
in water or a granny’s gait — weave together, building a world that feels at once like anything Studio Ghibli has made and wholly its own.
</item 65>

<item 66>
How to wake Art Cullagh and lift the Shadow Curse in Baldur’s Gate 3 (Polygon, 2023-12-19T18:16:57+00:00)
Now you can either sneak around and carefully try to catch him again, or you can get caught and just kill the shades. Either way, talk to Oliver again and he
won’t want to play with you, because he’s a jerk. Assuming you’ve already rescued Thaniel, you can tell Oliver that he needs to rejoin his other half. This will
eventually lead to another minor combat encounter.

Oliver will teleport you to the Moonrise Towers town square, alongside resurrected versions of his Mommy and Daddy Shades. Oliver will encase himself in a
shield and sic his undead minions on you. Each time you kill one of his enemies, Oliver’s shield will also take damage. You can also directly target the shield
with attacks. Break the shield one way or the other to talk to Oliver again. Persuade or threaten him and he’ll decide to rejoin with Thaniel.

Head back to camp again and talk to the now-complete boy.
</item 66>

<item 67>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And if you just enjoy a good yarn and have access to basically any screen and $15, then you’re a perfect mark too. It runs as well on console and PC as it does
on iOS and Android, so don’t fret about where you play, just do so and soon! Before Square Enix stops investing in all these oddities. —Chris Plante

22. Marvel’s Midnight Suns

Developer: Firaxis Games

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

[Ed. note: Marvel’s Midnight Suns was released in 2022, but it just barely missed the cutoff for our best video games of 2022 list, so it’s eligible for our
2023 awards.]

I know what you’re thinking: Another licensed Marvel game? Come on, right? But hear me out. I played Marvel’s Avengers, too, and this isn’t that.
</item 67>

<item 68>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
In Alan Wake 2, everyone’s story is happening at once, branching out in endless directions, and we might not know the genre until it’s too late. It’s a
hypertext mystery, an ergodic game that molds itself to an audience raised online, though few computers are in sight. It’s a game for a world suspended in an
endless second act — forever wars, live services, franchises, infinite scrolls — endlessly searching for a conclusion. —JR

2. Baldur’s Gate 3

Developer: Larian Studios

Where to play: PlayStation 5 and Windows PC

Baldur’s Gate 3 hit at the perfect moment. Despite the handful of truly great computer role-playing games that have been released since the early 2000s (Larian
Studios itself made waves with its Divinity: Original Sin series in 2014 and 2017), the genre has largely remained a modern niche. But times have changed:
Dungeons & Dragons has undergone something of a renaissance, thanks to actual-play series like Critical Role and Dimension 20.
</item 68>

<item 69>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
That’s why, of all the games I’ve played this year, the one I want to shout about from the rooftops is Masks of the Masks by Hazel Amber Goswick. The game is an
incredible piece of art: a tabletop RPG presented as a fully illustrated comic book, an homage to Bronze Age superhero stories just as Watchmen did, that
critically explores and examines the violence inherent in its medium. It’s an absolute joy to behold as you flip through it; you can feel the love,
consideration, and attention to detail dripping off of every move and every panel. Then, in play, it’s a revelation; a brilliant blend of Belonging Outside
Belonging and Powered by the Apocalypse that builds on some of the luminaries of both systems to create something that just sings. Plus, it has some of the most
wicked advancement mechanics I’ve run into in years, that both add to the play experience while heightening the ever-looming sense of dread and tragedy that’s
so essential to comics of that time period. Cannot recommend enough.
</item 69>

<item 70>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Galaxy-spanning faction quests give you plenty to do, but it’s the side quests that really make you feel like the captain in something Star Trek adjacent:
generation ships and superhero hideouts and colonies of clones. There’s good sci-fi here for those willing to make the journey.

It’s true that the game oversold the idea of a galaxy with over 1,000 planets, a number that pales in comparison to the game’s most obvious competitor, No Man’s
Sky. It’s a shame this became so much of the focus thanks to Bethesda’s marketing, because that same focus obscured the absolutely fascinating new game plus
mode at the game’s heart. Consider this: No Man’s Sky is the game that realizes the universe’s infinite number of planets, while Starfield realizes the
universe’s infinite number of possibilities. —Clayton Ashley

33.
</item 70>

<item 71>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
The change transforms queer materials into something more like cultural tchotchkes, further denying the queer subtext of trans masculinity and furthering the
sense of Orientalism pervading the Gerudo.

Tears of the Kingdom does introduce new armor sets that can play with expression, but none are explicitly feminine. Most are Zonai in origin, a fictional
ancient culture that borrows heavily from pan-Mesoamerican and Egyptian imagery. As such, it’s hard to read their skirts and body paint as feminine when these
were features of masculine presentation to their cultures. I guess there is the one-off Cece’s Hat, designed by a Hylian in Hateno, but it lacks a matching set
of top and bottoms. So, there’s nothing really replacing the gender nonconformity that the vai armor introduced in Breath of the Wild. But this would perhaps be
less notable if Link’s gender presentation wasn’t so ridiculed across Hyrule.

What pervades the land in place of calamity is not the evil of Ganon, but of gender deviance.
</item 71>

<item 72>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The second, just launched, is the wild Season of Discovery, which remixes and restructures the original WoW experience — interpolating staggered level caps,
shuffling class roles — in ways that might just change MMO design forever. WoW Classic is quietly, and paradoxically, where Blizzard is doing its most
forward-thinking work right now. —Oli Welsh

39. Fire Emblem Engage

Developer: Intelligent Systems

Where to play: Nintendo Switch

Fire Emblem Engage was designed for a very specific kind of sicko: one not particularly interested in the origin stories of a horde of teenagers, or the
politics of a bourgeoise academy, or what kind of tea a teacher prefers, but instead one obsessed with the endless minutiae of combat stats, weapon loadouts,
and team composition. I know this because I am one such sicko.

If you’ve read any of my reviews or essays on Polygon, then you know I prefer strategy games that can get out of their own way.
</item 72>

<item 73>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
But despite an influx of entries in recent years, few have exhibited as much mastery as Blasphemous 2. Building off of the strong roots of the first game,
Blasphemous 2 continues to use Spanish Catholicism as a narrative and aesthetic touchpoint, telling a twisted religious tale that’s about as far from
proselytizing as you can get.

After the success of the first game, the developers have focused on refining the combat, adding multiple weapons and bizarre, hidden customization options that
allow you to take command of how your character rips this world to shreds. The last time I played a 2D Metroidvania with this much polish and charm, it was
Hollow Knight. Blasphemous 2 might not reach those same heights, but it comes damn close. —Russ Frushtick

46. Party Animals

Developer: Recreate Games

Where to play: Windows PC and Xbox Series X

I do not know how Recreate Games managed to render some of the cutest animals I’ve ever seen.
</item 73>

<item 74>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Their best Ability is Dexterity, so their combat is more martial arts than swordplay. Monks don't get armor and only have a limited set of weapons available,
but they make up for it with Unarmed Strikes that deal extra damage. Monks take a little more finesse to play than Fighters.

Monk subclasses unlock at level 3 and include Way of the Four Elements, Way of the Open Hand, and Way of Shadow. Way of the Four Elements mixes in spells with
your Monk abilities (and uses renamed spells from the caster classes). Way of the Open Hand expands your attacks to include things like knocking down enemies or
pushing them with extra melee attacks. And Way of Shadow makes your Monk sneaky and stealthy (think of it as a ninja subclass).

Way of the Open Palm is the best subclass for a Monk. Consult our Monk build guide for more details on why, and to see which skills and feats to pick.
</item 74>

<item 75>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Picking the best class in Baldurs Gate 3 is one of the most important decisions you’ll make in the game — and you have to do it right at the start, with minimal
context to work off.

Your class mostly determines how your character will fight in Baldur’s Gate, but with 12 classes — and 46 subclasses total across them all — it’s not really an
easy decision. Here’s what to know about finding the best class (and the best subclass) for you in Baldur’s Gate 3.

All BG3 classes are ‘good’

The classes in Baldur’s Gate 3 — and in pen-and-paper D&D, for that matter — are all fairly well-balanced. There’s no single best class (barrelmancer aside) in
Baldur’s Gate 3, and the game gives you as many opportunities for creative problem solving as it does for punching. Finding the best class really just boils
down to how you want to play.
</item 75>

<item 76>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
wasn’t consigned to the newcomers, though. Larian Studios, fresh off two years of early-access development and riding the reputation it had garnered from
Divinity: Original Sin 2, saw fit to release a role-playing game in which you can kill off nearly every main character the moment you meet them. Remedy
Entertainment — let’s be honest, this group has always been strange — made a sequel that’s equal parts horrifying, hilarious, fun, and fabulous. And Nintendo?
Well, Nintendo had another banner year. That’s no surprise. The real surprise? It finally let go, and let players toy with the digital molecules of its most
revered series. More on this below.

As the year comes to a close, it’s intoxicating to see developers of all sizes, in every genre, with every tier of budget, mining the depths of interactive
design, branching this way and that as they follow their respective veins of gold. They’re nowhere near the bottom of that particular expanse, of course — and
that’s a heartening thought.
</item 76>

<item 77>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
Your Charisma Increases by 1, to a maximum of 20. Your Proficiency Bonus is also doubled for Deception and Performance Checks.

. Your Charisma Increases by 1, to a maximum of 20. Your Proficiency Bonus is also doubled for Deception and Performance Checks. Elemental Adept . Your spells
ignore Resistance to a damage type of your choice. When you cast spells of that type, you cannot roll a 1.

. Your spells ignore Resistance to a damage type of your choice. When you cast spells of that type, you cannot roll a 1. Moderately Armored . You gain Armor
Proficiency with Medium Armor and shields, and your Strength or Dexterity increases by 1, to a maximum of 20.

. You gain Armor Proficiency with Medium Armor and shields, and your Strength or Dexterity increases by 1, to a maximum of 20. Spell Sniper.
</item 77>

<item 78>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
this build, you’ll want to take One-Handed Mace in your Technique.

Vampiric Powers for Double Swing Barbarian build

Season 2 adds the new Vampiric Powers, which allow you to slot five additional abilities into your character to give you new effects. There are 22 total
Vampiric Powers, and each are class agnostic, meaning they’re not unique to any one class.

AaronActionRPG recommends these five Vampiric Powers:

Anticipation

Prey on the Weak

Ravenous

Domination

Metamorphosis

To insert those powers you’ll need to have these Pacts available on your armor:

8 Ferocity

3 Divinity

2 Eternity

Legendary Powers and Uniques for Double Swing Barbarian build

To make this build work, you’re going to need powerful Legendary Powers and Unique items to augment your build.

AaronActionRPG recommends these items:

Helm : Weapon Master’s Aspect

: Weapon Master’s Aspect Chest : Aspect of Numbing Wrath (dungeon drop)

: Aspect of
</item 78>

<item 79>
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
</item 79>

<item 80>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
All of which is why I find Tears of The Kingdom so damning — it denies such space for imagination. Its narrative is ultimately not just a perpetuation of
Hyrule’s status quo, but it introduces new constraints that deny queer subtext and even expression where once there was room before. And we can tease out these
changes by going back to the fulcrum of gender discourse in Breath of the Wild: Gerudo Town.

Gerudo Town is a gendered and raced space unlike the other settlements on the periphery of Hyrule. Alongside the bird people, fish people, and rock people, the
Gerudo are a vaguely Arabic or North African-coded, all female, matriarchal society. Their culture is a site of friction and humor in both games. The Gerudo are
at once obsessed with and scornful of men, found on pilgrimages to find their one true love, a monogamous myth perpetuated by their own teachings, or else
behind the walls of their single-gender desert city.
</item 80>

<item 81>
How to wake Art Cullagh and lift the Shadow Curse in Baldur’s Gate 3 (Polygon, 2023-12-19T18:16:57+00:00)
Head back to camp again and talk to the now-complete boy. Unfortunately, Thaniel alone won’t be able to end the curse on the lands. Instead you’ll need to
finish the mainline quest in Moonrise Towers. But at least Thaniel is whole again — and, more importantly, you have a brand new Druid friend to keep you company
on your adventures.
</item 81>

<item 82>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
As such, you’ll need to unlock new skills before enhancing existing ones:

Frenzy / Enhanced Frenzy Hammer of the Ancients / Enhanced Hammer of the Ancients / Furious Hammer of the Ancients Combat Frenzy Rallying Cry / Enhanced
Rallying Cry / Tactical Rallying Cry Hammer of the Ancients (ranks 2-3) Leap / Enhanced Leap / Power Leap Hammer of the Ancients (ranks 4-5) Death Blow /
Enhanced Death Blow / Warrior’s Death Blow / Death Blow (rank 2-5) Wrath of the Berserker / Prime Wrath of the Berserker / Supreme Wrath of the Berserker Pit
Fighter (ranks 1-3) Tempered Fury Furious Impulse (ranks 1-3) Walking Arsenal Hamstring No Mercy Expose Vulnerability (ranks 1-3) No Mercy (ranks 2-3) Swiftness
(ranks 1-3) Thick Skin (ranks 1-3) Counteroffensive (ranks 1-3) Defensive
</item 82>

<item 83>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
2025

Superman: Legacy: July 11

The first of the new Gunn/Safran projects to actually get a release date, Superman: Legacy seems expressly designed to break the DCEU mold. Henry Cavill is
moving on from the Superman role, and Gunn, who plans to script the film himself, made several pointed references to this film being a break from past visions
of Superman: He called the film “the true foundation of [their] creative vision for the DC Universe,” and said he “can’t wait to introduce [their] version of
Superman.” The advance description for this one currently just says it’ll feature the character “balancing his Kryptonian heritage with his human upbringing.”

The Batman Part II: Oct. 3

The long, contentious history behind 2022’s The Batman didn’t leave much room for hope: As one of those movies that got bounced from team to team for years,
changing shape at every bounce, it looked like a project that was destined to be driven more by market calculation than by a specific vision.
</item 83>

<item 84>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
(The Archfey exclusive) Witch Bolt Link yourself to a target with a bolt of lightning. Deal an additional 1-12 Lightning damage each turn by activating it.

Actions

Warlocks have one action, “Fey Presence,” which is exclusive to The Archfey subclass.

Features

Warlock Spell Slot — Used to cast Warlock spells, which can be regained by taking a short rest

Proficiencies

Weapons — Simple Weapons

— Simple Weapons Armor — Light Armor

— Light Armor Saving Throws — Wisdom and Charisma

— Wisdom and Charisma Skills — Choose two skills from Arcana, Deception, History, Intimidation, Investigation, Nature, and Religion

Warlock subclasses

The Warlock has a total of three subclasses, which are unlocked at at the beginning of the game. During character creation, you must pick the otherworldy patron
that you’ve decided to serve.

The Fiend

Warlocks with The Fiend subclass have struck a deal with a hellish fiend who strives for corruption and destruction.
</item 84>

<item 85>
EU says incoming rules for general purpose AIs can evolve over time (TechCrunch, 2023-12-11T17:57:55+00:00)
The Commission suggests the figure was picked with the intention of capturing current gen frontier models. However it claimed lawmakers did not discuss nor even
considered whether it would apply to any models currently in play, such as OpenAI’s GPT-4 or Google’s Gemini, during the marathon trilogues to agree the final
shape of the rulebook.

A Commission official added that it will, in any case, be up to makers of GPAIs to self assess whether their models meet the FLOPs threshold and, therefore,
whether they fall under the rules for GPAIs “with systemic risk” or not.

“There are no official sources that will say ChatGPT or Gemini or Chinese models are at this level of FLOPs,” the official said during the press briefing. “On
the basis of the information we have and with this 10^25 that we have chosen we have chosen a number that could really capture, a little bit, the frontier
models that we have.
</item 85>

<item 86>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It’s a matter of local pride.

The streets of Metro City are part training grounds, part beginning of a silly, epic worldwide adventure where you learn the basics of Street Fighter 6.
Untethered from any serious game narrative canon, Street Fighter 6 lets players of all skill levels and stripes have fun in World Tour mode.

Street Fighter 6’s approachability extends to its innovative new control scheme, an addition called Modern Controls. While the six-button layout from the very
first Street Fighter is still available, after multiple attempts at giving players a simplified control scheme, Capcom’s finally cracked it. Modern Controls are
not only comparatively easy to grasp — they’re pretty viable competitively.

But it’s the finely honed one-on-one fighting mechanics, governed by a streamlined set of meters and flashy new moves, that give Street Fighter 6 its longevity.
Thanks to a well-populated social space called the Battle Hub, and a rock-solid online infrastructure, there’s a robust community of other Street Fighter fans
to battle against on a daily basis.
</item 86>

<item 87>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The book itself has a stunning and distinct art style that immediately transports you into the doom metal fantasy of the setting; but that’s only a small part
of its allure.

Unlike many TTRPGs that one merely has aspirations of playing one day, Mörk Borg does everything in its power to make the game easy to run. Although it’s a
short read, no line is wasted. Even item descriptions are dripping with hints at nefarious deeds one must have done to acquire them. The optional classes are an
absolute delight for those of us that savor the idea of playing the unsavory. From the esoteric introverts that choose to make their hovel far from prying eyes
to the unfortunate discarded-at-birth cutthroats who’ve had to scratch out a living any way they can, there is something for everyone. There is always the
option of creating something more tailor-made if none of the classes are appealing, but I appreciate that Mörk Borg offers beginner-friendly ideas and
archetypes to help you create something that fits right into the gritty setting.
</item 87>

<item 88>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
For more information on the classes in Baldur’s Gate 3, consult our overviews on the Barbarian, Bard, Cleric, Druid, Fighter, Monk, Paladin, Ranger, Rogue,
Sorcerer, Warlock, and Wizard classes.
</item 88>

<item 89>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Almost every champion has felt viable throughout the year — no small feat for a game with over 140 playable characters — and it’s led to great fun and variety
on the solo queue ladder and in professional play, where an exciting Worlds just wrapped up.

But there’s another reason League had an outstanding 2023: Arena, a new game mode introduced during the game’s summer event. Arena is a 2v2v2v2 battle mode with
fast-paced chaos, using League’s roster of champions in a more approachable and containable setting (and with less rage-inducing teammates). The mode was
removed after the conclusion of the summer event, but is reportedly returning soon. It can’t possibly come soon enough; I know how I’ll be spending a good chunk
of my winter. —Pete Volk

Related Arcane is officially League of Legends canon now

41.
</item 89>

<item 90>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Triangle Agency

“I laughed so hard my face hurt.” —me, 10 minutes after my first session of Triangle Agency

I love a game with style and a clear, fun point of view, so I’ve been a fan of Triangle Agency since I picked up its player guide in beta form earlier this year
(to prep for writing a published adventure for the game). Written in the form of a cheerful, slightly threatening employee handbook, the Field Agent Manual
guides you through the creation of your supernaturally powered character, then gets you ready for your role finding and containing Anomalies that threaten the
nature of reality. After your team’s morning meeting, of course.

Beyond the style of the materials, though, playing the game was an absolute blast. The mix of mundane life, weird occurrences, and corporate BS created a
fast-paced game experience that was playful and easy to understand (just count those threes!
</item 90>

<item 91>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
We're spending a week diving deep into the stories behind your favorite vampires. Who says we only get to celebrate vampires at Halloween?

You know what’s cooler than a vampire story? A story that’s not a vampire story, but surprise — it has vampires.

The surprise vampire is a rich tradition, unfolding across many different media intended for all kinds of audiences. Sometimes it is a prominent part of a story
that’s made richer for the unexpected presence of a bloodsucker.

Sometimes it is subtle, an easily missable detail that rewards only the most observant. In the best version, the vampires are always there, in the background,
waiting for you to discover them — just like in real life.

Here are some of our favorite examples.

Baldur’s Gate 3: Astarion

If Baldur’s Gate 3 was your introduction to the Forgotten Realms of Dungeons & Dragons, you might be shocked to find out about a lot of stuff that’s tucked away
in the world’s most famous tabletop role-playing game.
</item 91>

<item 92>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—Clayton Ashley

33. System Shock

Developer: Nightdive Studios

Where to play: Windows PC

In a year of several stellar remakes and immersive sims, it wouldn’t have been surprising if System Shock showed its age of nearly 30 years. At least, it would
have been understandable if the changes needed to update the game would leave it nigh unrecognizable. That’s why Nightdive Studios’ accomplish is so impressive:
It updated the 1994 classic with a slick coat of modern paint while also preserving what made the game so thrilling in the first place.

The element where that’s most evident is in the game’s look, which captures all of the original System Shock’s garish cyberpunk neons and frightening enemies in
a style that appears like a modern high-fidelity game at a distance, but subtly transforms into retro pixel bitmaps on closer inspection.
</item 92>

<item 93>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
This guide assumes that you’re over level 50, have access to all 58 skill points, and are making progress on your Paragon Boards. If you want more detailed
information about the item affixes you want to look for on your gear, or why these Legendary powers are great for your build, check out the original MaxRoll
guide.

Best skill points for Sorcerer Firewall endgame build

This build utilizes Firewall as its core skill and main means of dealing damage. It also uses Fire Bolt, Inferno, Teleport, Ice Armor, and Flame Shield.

Since you need all 58 points for this build, the order you select these skills in doesn’t matter as long as you have the pre-requisite points in the earlier
Skill Tree tiers.
</item 93>

<item 94>
Rogue Trader’s role-playing embraces the brutality and freedom of Warhammer 40K (Polygon, 2023-12-06T13:00:00+00:00)
For 40K fans, this is a rare treat — a game that digs past the heroic facade of bolters and battles and taps into the grimdark dystopia that makes this
particular sci-fi setting so damn compelling.

Warhammer 40,000: Rogue Trader will be released on Dec. 7 on Windows PC. The game was reviewed using a pre-release download code provided by Owlcat Games. Vox
Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via affiliate links.
You can find additional information about Polygon’s ethics policy here .
</item 94>

<item 95>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
There have been many, many games in the franchise, but none have reached the heights of Armored Core 6: Fires of Rubicon. The levels have never had such ruined
beauty, the enemies have never been as satisfying to fight, and the characters have never been more endearing. An ingenious new game plus mode packs the game’s
story with surprises while you continue to build out your arsenal.

Perhaps the decades-long wait for a new Armored Core game is part of the reason, because the lessons FromSoftware learned creating and popularizing Dark Souls
are evident here. Bosses now put you through dastardly skill checks in classic Soulsian fashion. Many of them tower over the landscape, making you, the pilot of
a giant robot, feel small. These set-piece fights are some of the most thrilling moments you could play in a game this year. They certainly have some of the
most memorable lines.

But Armored Core 6 doesn’t just get badass one-liners stuck in your head; its gameplay lingers, too.
</item 95>

<item 96>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And there is already loads of content to support that kind of time investment. —RG

Related Diablo 4 activates and frustrates my lizard brain

27. Hitman World of Assassination: Freelancer mode

Developer: IO Interactive

Where to play: PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

Hitman World of Assassination’s Freelancer mode, which debuted in January and puts a roguelike twist on Agent 47’s globe-trotting murder-for-hire missions,
isn’t for the faint of heart. It demands constant improvisation, to a degree that can challenge even veteran Hitman players. Repeated failures can make it feel
more frustrating than fun.

But as every fan of roguelikes knows, these high-stakes experiences have the capacity to deliver a sense of exhilaration like nothing else. Pulling off multiple
daring kills, hiding the evidence (or going out with a bang), and trying to make it out alive with all the gear you brought into the mission — it’s tense and
thrilling, every time.
</item 96>

<item 97>
How to wake Art Cullagh and lift the Shadow Curse in Baldur’s Gate 3 (Polygon, 2023-12-19T18:16:57+00:00)
Art Cullagh is a sleepy man in the Last Light Inn of Baldur’s Gate 3’s second act, and he’s the key to breaking the Shadow Curse that plagues the Shadow-touched
lands.

Once you make it into act 2 and reach the central hub of the Last Light Inn, you’ll be able to wake up Art, locate Thaniel, defeat Oliver, and finally recruit
Halsin as a real companion for your party. All of that takes place during a lengthy quest that will take you all across these new lands and to the edge of
Moonrise Towers.

In this Baldur’s Gate 3 guide, we’ll walk you through how to wake up Art Cullagh and how to break the Shadow Curse in act 2.

Wake up Art Cullagh

Once you reach the Last Light Inn in the Shadow-cursed Lands, head back to your camp and talk to Halsin.
</item 97>

<item 98>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
For Warlocks, it’s best to focus on weapon and armor proficiencies:

Drow ’s Drow Weapon Training adds weapons like the rapiers and hand crossbows

’s Drow Weapon Training adds weapons like the rapiers and hand crossbows Humans ’ and Half-Elves ’ Civil Militia add spears, pikes, halberds, and glaives along
with shields

’ and ’ Civil Militia add spears, pikes, halberds, and glaives along with shields Githyanki Martial Prodigy means you get medium armor along with longswords and
greatswords

Martial Prodigy means you get medium armor along with longswords and greatswords Dwarven Combat Training gets you battleaxes, handaxes, light hammers, and
warhammers. The Shield Dwarf subrace also gets you Medium Armor

When you’re creating and leveling up your Warlock, Charisma (for spellcasting) is your most important stat.
</item 98>

<item 99>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Furthermore, in the process of putting a game together, I found a glut of free online tools from dungeon generators to NPC character sheet generators that made
game prep a breeze. I find myself coming back to this game again and again with each game session only giving me ideas for future campaigns. I know I’m not
alone in this feeling given the number of Mörk Borg-compatible games that have sprung up this year, from Pirate Borg to Chris Lockey’s upcoming Abyss of
Hallucinations.

I’m Sorry Did You Say Street Magic

Madison Durham, writer and journalist, staff writer at Reviewed

To me, some of the most joyful moments in tabletop gaming come from the experience of creative collaboration — the magic of making something new with friends,
be it a narrative, a character, a world, or in this case, a city. I’m Sorry Did You Say Street Magic by Caro Asercion is a GM-less city-building game, played
between a group of two to six people with a stack of index cards and your favorite writing utensils.
</item 99>

<item 100>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
As far as games go, there are probably very few out there that require such a strict fidelity to the road laid out before you, but City of Winter uses this
structure to facilitate the kind of deeply resonant character arcs and development that many role-players crave in their games. An astoundingly complex game,
bringing your best stories to the table will leave you with a sense of loss and belonging that seem to walk together, hand in hand.

Dead After Dinner

Jason Morningstar, owner, creative director, and lead designer at Bully Pulpit Games

Jenn Martin’s game Dead After Dinner combines the relentless procedural revelation of For the Queen with Knives Out-style murder mystery, and it is endlessly
hilarious. Everyone is part of a miserable family stuffed with resentment, somebody is getting killed, there will be uncomfortable questions, and a murderer
will definitely be revealed. Or will they? Dead After Dinner is a truly pick-up-and-play murder mystery that will delight you and your scenery-chewing friends.
</item 100>

<item 101>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I also do not know how Recreate made me completely OK with picking up these cute animals and flinging them into black holes, poison clouds, or freezing tundras.
The second the match starts in Party Animals, all those cute fluffy corgis, rabbits, kitties, and ducks become my enemies. I will beat them with a bat until
they can’t wake up anymore, and I won’t think twice about it. Party Animals may have made me a monster? I don’t know.

The Gang Beasts-esque wiggly physics mixed with the cute characters makes for a perfect party game of fluffy fighting. —Julia Lee

Related September games you might have missed

45.
</item 101>

<item 102>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
Many more compliment Link’s appearance in strictly feminine terms. As both the Gerudo chieftain Riju and armor shopkeep Greta address Link as if he’s in
disguise, we can infer that many perhaps see Link as a non-conforming person moving through the city.

The presence of a black-market armor shop further denies any gender essentialist notions like the ones that suggest Vilia is a man dressed as a woman. In Breath
of the Wild, the shop’s covert dealings of Gerudo armor for men suggests that there must be men in the all-female race, leaving one to assume trans men may be
born of the Gerudo and, while not sanctioned in the city, are integrated into their material culture. But Tears of the Kingdom does away with almost all of the
queer subtext brimming just beneath Breath of the Wild’s surface.

Vilia is one of a handful of named characters missing from Tears of the Kingdom, and there is no mention of her memory.
</item 102>

<item 103>
Rogue Trader’s role-playing embraces the brutality and freedom of Warhammer 40K (Polygon, 2023-12-06T13:00:00+00:00)
I create my custom protagonist, determining stats and bonuses based on my backstory, home world, and so on. I’m then thrust into a high-pressure job interview
as a potential heir to a Rogue Trader aboard her flagship. Little do we know that there’s a coup in the works, and traitors aboard the ship. After a deadly
struggle against heretics and demons, I ascend to the position of Rogue Trader. I’m the captain now, and I get to decide how to run my ship.

This is a vast game, with tons of features you’d expect from a CRPG — companions (each with their own narrative paths and conversation trees), top-down
strategic combat, and branching choices that impact the world around you. I get to make choices all day — in fact, that’s part of the gig of a Rogue Trader.
Some are more important than others; whenever I get to specific points in the story, I can choose from one of three major paths.
</item 103>

<item 104>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Here’s what we found.

City of Winter

Linda Codega, Ennie Award-winning entertainment journalist

My friends and I still talk about the weekend we spent playing City of Winter. With lightweight rules but a heavy emphasis on the kind of ephemera usually
reserved for much crunchier games, creating space for this game is almost as important as who you chose to play it with. Characters travel along a cloth map
that illustrates a landscape with only barest indications of topography; the focus instead relies on themes of assimilation, diaspora, and — most importantly to
the narrative — baggage. As a family of immigrants (bound by blood or by choice), players describe their home, their traditions, and then, as a darkness comes
from the west side of the map, they leave it all behind, choosing what traditions and rituals they pick up from the places they visit and what they hold on to
from their homeland.
</item 104>

<item 105>
Early impressions of Google’s Gemini aren’t great (TechCrunch, 2023-12-07T16:12:30+00:00)
I tried the same prompt and got a very similar response. ChatGPT, by contrast, gives a bullet-list summary with citations to news articles:

Interestingly, Gemini Pro did provide a summary of updates on the war in Ukraine when I asked it for one. However, the information was over a month out of date:

Google emphasized Gemini’s enhanced coding skills in a briefing earlier this week. Perhaps it’s genuinely improved in some areas — posts on X suggest as much.
But it also appears that Gemini Pro struggles with basic coding functions like this one in Python:

Tried gemini based Bard, and well, it still can't write intersection of two polygons. It's one of those rare relatively simple to express functions that wasn't
ever implemented in python, there is no stack overflow post, and all these models fail on it.
</item 105>

<item 106>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Our best-of-the-year list reflects that range.

How the Polygon top 50 list works

Every year, the staff’s film fans create individual ballots to reflect their top movies, with an option to rank them numerically or just weight them. We use
these ballots to generate a collective list, weighted by strength of opinion to make sure a much-seen mainstream movie doesn’t have too much advantage over a
terrific but underseen indie. And then we put it all out there for your enjoyment. The top 10 picks on each our staff’s lists will be listed in the comments.

Any movie released in the US this calendar year is eligible, but since we are publishing this in early December, some December releases are underrepresented. We
hope you’ll find a new favorite here on our list of the best movies of 2023.

Honorable mentions Movies that received votes but did not crack our top 50: The Pope’s Exorcist, Bottoms, Rye Lane, No Hard Feelings, Hundreds of Beavers, Evil
Dead Rise, Guardians of the Galaxy Vol.
</item 106>

<item 107>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Where Bards come into their own, though, is with Bardic Inspiration — a way to boost the rolls of their allies — and their spells that are a nice mix of utility
and offensive magic.

Bards get three subclasses at level 3: College of Lore, College of Valor, and College of Swords. College of Lore Bards get a lot of useful skills to use outside
of combat and get to use their Bardic Inspiration to make enemies weaker, College of Valor Bards help their allies hit even harder, and College of Swords Bards
focus on a swashbuckling style of combat.

College of Valor is the best subclass for a Bard. Consult our Bard build guide for more details on why, and to see which skills and feats to pick.

Best class for magic damage: Wizard

Wizards are the archetypical caster class. They are the only Intelligence-based class in Baldur’s Gate 3 and have the most spells — and the most spell slots to
cast them — of all of the casters.
</item 107>

<item 108>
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
</item 108>

<item 109>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Finding the best class really just boils down to how you want to play. Even when playing solo, you’ll still manage the rest of your party, so you’ll get to
experiment with multiple classes at once.

BG3 classes have strengths outside of combat

Your character’s class is mostly about combat, but the underlying Ability Score that it relies on affects the other skills you’ll use to interact with the
world. Baldur’s Gate 3 assigns your Ability Scores automatically (though you can tweak it in the character creator), so each class’s primary ability will be
your highest score.

Bards and Sorcerers are both Charisma-based classes, for example. Their high Charisma will also make them good at skills like Persuasion, Deception, and
Intimidation. Out of combat, those classes will be better at talking their way out of (and into) trouble and lying. Wisdom-based classes like Clerics or Druids
will be more insightful and perceptive of their surroundings.
</item 109>

<item 110>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The game improves upon Star Wars Jedi: Fallen Order in every conceivable way, with a more entertaining, action-oriented start and a ton of aerial movements and
lightsaber stances that make you feel even more like a seasoned Jedi Knight. Quality-of-life improvements like fast travel make the game less frustrating to
play, while the new locales packed with hidden collectibles and upgrades make exploration more rewarding.

But what makes Jedi: Survivor truly special isn’t this crude matter, but its luminous heart. You feel it in the memorable characters you meet on your galactic
journey, be it the people you help or the friendships you forge and reconcile with. It’s in the classic, crowded cantina where you actually want to go check in
with the barkeep. It’s in the tactile, reverent way you craft your lightsaber. And it’s in the kinetic set-pieces that remind you of the serials Star Wars was
originally inspired by. At its best, you really can feel the Force around you. —CA

31.
</item 110>

<item 111>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
According to a waitlist link OpenAI posted in Discord, the monetized version will be called ChatGPT Professional. The waitlist document includes the benefits of
this new paid version of the chatbot which include no “blackout” windows, no throttling and an unlimited number of messages with ChatGPT — “at least 2x the
regular daily limit.”

December 2022

ShareGPT lets you easily share your ChatGPT conversations

A week after ChatGPT was released into the wild, two developers — Steven Tey and Dom Eccleston — made a Chrome extension called ShareGPT to make it easier to
capture and share the AI’s answers with the world.

November 2022

ChatGPT first launched to the public as OpenAI quietly released GPT-3.5

GPT-3.5 broke cover with ChatGPT, a fine-tuned version of GPT-3.5 that’s essentially a general-purpose chatbot.
</item 111>

<item 112>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
However, the WoW Classic team’s philosophy has evolved since it was released: [Blizzard] initially was very serious about releasing the game without any
changes, but these days the team feels that some changes need to be made,” Harper said.

“I’m not an expert in Fortnite, but a smart game developer will pay close attention to the features that spark that nostalgic joy and keep those in the
forefront, while considering retaining modern conveniences that players appreciate.”

Epic hasn’t shown its full hand for the new-old version of its own game, but it does sound like some of Fortnite’s quality of life improvements will be sticking
around, including sprinting and “mantling,” a parkour-like move that lets players climb over obstacles. In recent years, Epic has sprinkled all sorts of zany
mobility options onto its map, letting players fall through the sky, pilot biplanes or (our personal preference) roll in a giant hamster ball to get around
faster.

“With MMOs, it’s easier than ever for gaming experiences to be lost completely to time.
</item 112>

<item 113>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
Your second most important stat kind of depends on how you play outside of combat, but Constitution is also a good option for the hit points — Warlocks, like
Sorcerers, have a tendency to be glass cannons. Make Charisma your highest stat and Constitution your second highest.

You’ll pick your Warlock subclass at level 1, but the pact you choose here is actually less important than the Eldritch Invocation you get at level 2 — that
said, go with the Great Old One for the most broadly useful features. Your Eldritch Invocation powers up your Eldritch Blast spell — the bread-and-butter spell
for Warlocks — and turns it into an Agonizing Blast.

Best Warlock feats in BG3

Every four levels, you’ll get the option to either increase your stats or choose a Feat. Feats are special talents that add features to your character. If
you’re happy with your stats and start taking Feats, Warlocks can benefit from:

Actor .
</item 113>

<item 114>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
), got every player invested in our characters and each other (even in a group of total strangers), and allowed the whole table to lean into both the strange
and ridiculous nature of life. This year, it was just the kind of joy that I needed.

2023 was a personal tabletop gold mine. We finally got Brennan Lee Mulligan’s first official 5e homebrew; I discovered tabletop meetup hub and game master meat
market StartPlaying.Games, where you can, as I have, hire a handsome Scottish man to D&D dominate you and your friends every week; and I played a ton of my new
favorite party game, As You ’Wich. It’s a dead-simple hand-builder that, for me at least, boils down to convincing your nephews to eat disgusting sandwiches
(hair, mustard, and broken glass on marble rye, absolutely not toasted).
</item 114>

<item 115>
Rogue Trader’s role-playing embraces the brutality and freedom of Warhammer 40K (Polygon, 2023-12-06T13:00:00+00:00)
“In the grim darkness of the far future, there is only war.” That’s the tagline of Warhammer 40,000, one of the most over-the-top and brutal sci-fi settings
around. But even in a merciless, brutal dystopia that grinds its people into dust, some get to enjoy being on the top of the food chain. Warhammer 40,000: Rogue
Trader is about the perils and pleasures of being atop that particular hierarchy.

Rogue Traders in 40K are freelance explorers, scouting the far frontiers of the Imperium of Man. It’s a risky career, but it comes with luxurious rewards:
agency, freedom, power, and a giant flagship. As the player, I explore a system of the Imperium with a loyal crew of companions, making impactful choices and
determining the fate of those around me.

Rogue Trader is a computer role-playing game in the vein of Baldur’s Gate 3 or Pillars of Eternity.
</item 115>

<item 116>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
Warlock class features

Hit Points

Hit Dice — 1d8 per warlock level

1d8 per warlock level Hit Points at 1st Level — 8 + your Constitution modifier

— 8 + your Constitution modifier Hit Points at higher levels — 5 + your Constitution modifier per warlock level after 1st

Cantrips

The Warlock starts with two cantrips from the Warlock cantrip list.

Baldur’s Gate 3 Warlock Cantrips Cantrip Description Cantrip Description Blade Ward Take only half the damage from Bludgeoning, Piercing, and Slashing attacks
Bone Chill Prevent the target from healing until your next turn. An undead target receives Disadvantage on Attack Rolls. Eldritch Blast Conjure 1 beam(s) of
crackling energy. Friends Gain Advantage on Charisma Checks against a non-hostile creature. Mage Hand Create a spectral hand that can manipulate and interact
with objects. Minor Illusion Create an illusion that compels nearby creatures to investigate.
</item 116>

<item 117>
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
</item 117>

<item 118>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It was an ambitious promise, to be sure, but four years and a whole pandemic after the studio announced the long-awaited sequel at BlizzCon 2019, it’s here, and
it’s fantastic.

But Diablo 4’s marriage of tone, action, and role-playing isn’t what makes it so good. In addition to all of those other things, Diablo 4 is the best launch
we’ve seen for a new “living game” in recent memory.

With the likes of Destiny, Anthem, and even Diablo 3, it was clear from the start that there were some nuggets of potential. But being a fan meant slogging
through mountains of frustration just to taste a morsel of what you’d hope those games would become. Playing these games early on was a kind of gamble.

Diablo 4, however, is unlike any of those projects, because its systems were deep and nuanced from the start, enough to spend hundreds of hours growing your
character. And there is already loads of content to support that kind of time investment.
</item 118>

<item 119>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
Best Barbarian leveling build

This build is based off Lexyu’s Barbarian leveling guide at IcyVeins, and is purely for leveling: i.e., allocating your 58 skill points between levels 1 and 50.
If you want more detailed information about the item affixes you want to look for on your gear, or which other Legendary powers are great for your build, check
out the original IcyVeins guide.

Best skills for leveling

Most Barbarian leveling guides you’ll find make use of Hammer of the Ancients as your primary skill, as it deals massive damage while remaining very cheap to
cast. In this build, you’ll also use Frenzy, Death Blow, Rallying Cry, Leap, and Wrath of the Berserker.

Here are the best skills for a Barbarian leveling build, organized by the exact order you should purchase them in — bearing in mind that some skills require you
to allocate a number of skill points in the tree in order to unlock them. As such, you’ll need to unlock new skills before enhancing existing
</item 119>

<item 120>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
Is Warlock the best class for you in BG3?

Warlocks sacrifice the number of spells that they know for sheer power. Every Warlock spell slot is the same — the highest level available — and they recharge
on a short rest instead of a long rest. Warlocks aren’t as versatile as other caster classes, but what they do, they do well.

Warlocks are a great class for you if you want to play a dedicated caster class, but don’t want to deal with all the prep work that classes like Wizards
require. You’ll still get to use (a lot of) magic, but you won't have to manage a binder full of spells every morning.
</item 120>

<item 121>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
For weapons, Barbarians get a wide range of heavy hitters like battleaxes and warhammers. Every Barbarian gets the Rage ability that lets them hit even harder
and reduce damage during combat (and only during combat).

When you hit level 3, you get to choose from the Wildheart, Berserker, or Wild Magic subclasses. Wildheart lets you modify your Rage ability with animal-themed
tweaks like healing, jumping, or a stampede. Berserker is a lot more straightforward and focuses on hitting (extra) things and throwing. And Wild Magic adds a
magical flair to your Rage with a random magical effect and improved saving throws against magic for you and your allies.

Berserker is the best subclass for a Barbarian. Consult our Barbarian build guide for more details on why, and to see which skills and feats to pick.

Best class for magic: Druid

Druids are the nature-based casters of Baldur’s Gate 3.
</item 121>

<item 122>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The best games this year told their stories in interesting ways, be it ignoring your superpowers to bike through your old neighborhood in Queens, a musical
number, or fractured memories hidden in a puddle. But Baldur’s Gate 3 takes experimental storytelling to another level. Every choice and every new direction is
a simple success, fail, or crit away. One roll of the dice after another can take you all the way from a crashed Nautiloid to the city of Baldur’s Gate itself.

In a year filled with beautiful stories and powerful moments, it’s the spinning whir of Baldur’s Gate 3’s d20 that defined video game storytelling in 2023. —RG

1. The Legend of Zelda: Tears of the Kingdom

Developer: Nintendo EPD

Where to play: Nintendo Switch

Princess Zelda is missing. Ganondorf has returned, somehow, and he’s really hot. So an age-old hero in a green tunic has to step in.
</item 122>

<item 123>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Best healer class: Cleric

Clerics are the other side of the Paladin’s mix of magic and melee. They’re not quite as frontline in combat with only Light and Medium armors, but they get
more (and more powerful) spells. Clerics also get an extra boost with Channel Divinity that gets them an extra (Divine) magic ability like Turning Undead to
drive away zombies or Guided Strike that gives a +10 to Attack Rolls.

When you make a Cleric, you choose a subclass (Domain) from a list of seven: Life, Light, Trickery, Knowledge, Nature, Tempest, and War. Each Domain has
different spells, actions, and even proficiencies associated with hit.
</item 123>

<item 124>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—JL

20. Chants of Sennaar

Developer: Rundisc

Where to play: Nintendo Switch, PlayStation 4, Windows PC, and Xbox One

In Chants of Sennaar you climb up a kind of Tower of Babel, and your job is to decipher the distinct language each group of people speaks, eventually aiming to
translate fluidly from one language to another. You do so by matching pictographic symbols — the characters for each language — to images of the nouns, actions,
and concepts in a large dictionary-style book.

It sounds complicated, but it’s wonderfully fun because the mechanics are so simple. You explore the isometric world — which is rendered in a gorgeous
cel-shaded style — witnessing interactions between cultures and attempting to puzzle out the meaning of their written words. The game parcels out words for you
to assign meaning to in little packets, to avoid overwhelming you. By the end, you’ll have translated numerous languages, and scaled your way to the top of the
tower. Perhaps you’ll even change the tower itself.
</item 124>

<item 125>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
If you’re bound to The Archfey, you’ll gain an action named “Fey Presence,” which will charm or frighten nearby foes.

The Archfey also has two exclusive spells — Faerie Fire and Sleep.

Best Warlock subclass and build in BG3

Baldur’s Gate 3 races don’t really have any direct impact on your class, but certain races and subraces come with features that play well with certain classes
like extra movement or proficiency with certain weapons.
</item 125>

<item 126>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
This was a year of upheaval in video games. The industry has shapeshifted over the past 12 months, and it’s not all due to Microsoft’s lengthy acquisition of
Activision, Blizzard and King. While Xbox executives were defending the legality of a $69 billion deal that would create the third-largest video game studio in
the world, smaller companies were firing staff and shutting down entire teams, even amid fervent collective-bargaining efforts. It’s been a wild ride.

In 2023, the main factors molding the video game landscape were consolidation, layoffs and unionization, with each of these phenomena feeding into each other.
This past year, the video game industry shrank, even as it grew financially.

Consolidation

When Microsoft's purchase of Activision-Blizzard-King was finally approved on October 12, 2023 after nearly two years of regulatory hurdles, it became the
world’s third-largest video game studio by revenue.
</item 126>

<item 127>
Diablo 4 season 2’s biggest draw is its quality-of-life updates (Polygon, 2023-10-04T20:01:00+00:00)
Diablo 4’s Season of Blood brings some cool new vampire powers into the fold, but the real star of the action game’s second season is its sweeping
quality-of-life changes. Players will now have an easier time leveling up, gaining quality loot, and just navigating the open world of Sanctuary.

Game director Joe Shely and associate game director Joe Piepiora sat down to do a roundtable interview with Polygon and other outlets ahead of Blizzard’s Oct.
4th livestream, and gave additional context to Nightmare Dungeon changes, Renown, and more.

One of the most notable changes for players in Diablo 4’s second season update will be an increase in experience gains. Blizzard claims players will be able to
reach the level cap of 100 about 40% faster than in Season of the Malignant — which already increased experience gains compared to Diablo 4’s launch. This
process should be much smoother for players as well, as monsters will now match their levels between 55 and 75.
</item 127>

<item 128>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
They’re the most magic-focused of the melee classes. They get all armors and shields, along with a good mix of weapons. Choosing from the three subclasses —
Oath of the Ancients, Oath of Devotion, and Oath of Vengeance — determines what kind of magic you get. Oath of the Ancients adds in healing magic, Oath of
Devotion gets defense-focused magic, and Oath of Vengeance adds offensive magic. Paladins also get a handful of other spells for dealing out even more holy
justice.

Oath of the Ancients is the best subclass for a Paladin. Consult our Paladin build guide for more details on why, and to see which skills and feats to pick.

Best class for speed: Monk

Monks are a melee class kind of like Fighters, but with a lot more pizzazz. Their best Ability is Dexterity, so their combat is more martial arts than
swordplay.
</item 128>

<item 129>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Rangers get Light and Medium Armors and some of the more basic weapons.

Rangers also make a lot of choices during character creation (and leveling up) that determine how they play. At level 1, you’ll choose a Favored Enemy — a
preferred quarry — and a preferred environment that grants you some magical spells.

At level 3, you get to choose a Ranger subclass from Beast Master, Gloom Stalker, or Hunter. Beast Masters get a Companion animal that fights along side you,
Gloom Stalkers focus on stealth, and Hunters get to specialize their melee abilities.

Hunter is the best subclass for a Ranger. Consult our Ranger build guide for more details on why, and to see which skills and feats to pick.

Best class for damage: Barbarian

Barbarians are all about combat. They get light and medium armor (and shields), but they’ve also got the option to keep their AC up even without wearing armor.
</item 129>

<item 130>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
It’s easy to say that won’t happen to us. But it can happen, and it does, and as consolidation increases, bulk layoffs are only going to occur more often.

Unions

Unionization is one approach that can help protect the livelihoods of people in the video game industry, and there was progress on this front in 2023.
Developers at multiple studios now have union support, from small indies to AAA powerhouses.

Microsoft is currently the home of the industry’s largest union, with representation for more than 300 quality assurance workers at ZeniMax Media. ZeniMax is
the parent company of Bethesda, id Software and Arkane, and Microsoft purchased the whole caboodle for $7.5 billion in 2021. Microsoft formally recognized the
ZeniMax union this January and the parties started negotiating in April. In December, Microsoft announced it would hire 77 contract workers as full-time
employees under the ZeniMax Workers United-CWA union.
</item 130>

<item 131>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Should you play a custom or an Origin character in BG3?

Baldur’s Gate 3 gives you the option to play as an Origin character, meaning you can just choose one of the NPCs from your party and play as them right out of
the gate. It’s a perfectly fine way to play if you really don’t want to go through the process of picking out a race and background for your character.

That said, you’ll also be limited to that character’s predetermined story. It’s a bit more work at the beginning, but you’ll have a lot more freedom to
experience the entire story of Baldur’s Gate 3 if you make a custom character. With all that in mind...

Which BG3 class (and subclass) is best for you?

Distinctions like caster vs. puncher or melee vs. ranged don’t really work for Baldur’s Gate 3 (or D&D). There’s a lot of overlap in the classes — especially as
you level up.
</item 131>

<item 132>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
The great thing about Baldur’s Gate 3 is how it centers all that weird stuff — like Astarion, a haughty elf that you can either play as or recruit to your party
very early on, and guess what? He’s a vampire! And dealing with his vampirism is a huge part of the game, should that be something you want to do.

The Matrix Reloaded: The Merovingian’s Henchmen

Like a lot of ideas in the Matrix movies, a seemingly throwaway line leads to a blink-and-you’ll-miss-it scene with wild implications for everything you’re
looking at. In The Matrix, The Oracle tells Neo that things that go bump in the night are in fact real, the result of a program misbehaving, an error in the
virtual world of The Matrix. In The Matrix Reloaded, we meet some of those misbehaving programs in the form of the Merovingian’s henchmen.
</item 132>

<item 133>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
(ranks 1-3) Counteroffensive (ranks 1-3) Defensive Stance (ranks 1-3) Slaying Strike (ranks 1-3) Aggressive Resistance Prolific Fury

Best Weapon Expertise setup for leveling

Once you unlock the Weapon Expertise system for your Barbarian, you’ll want to place the two-handed sword in your Technique slot. This will cause all of your
Hammer of the Ancients damage to make enemies Bleed.

Best Legendary Aspects for Barbarian leveling build

When you first start your new character, complete these three dungeons first in order to collect their Aspects. Then place them on a piece of gear (ideally
jewelry, when possible). Just keep in mind that you should replace these Legendaries with new versions using the imprint system every few levels.

Aspect of Ancestral Force (Sunken Ruins dungeon in Scosglen) — Hammer of the Ancients quakes outwards,
</item 133>

<item 134>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
While his developers imagine Link as a blank slate for players of all identities, Sarah Stang contends that Link’s gender expression has never been incorporated
into that vision. “Though featuring an androgynous protagonist can be viewed as progressive in a Western context,” she argues, “Link’s design fits in with
Japanese cultural preferences and was therefore not an overly risky choice for Nintendo.”

Breath of the Wild’s gender trouble continued closer to release, as a series of leaked screenshots revealed Link’s encounter with the character Vilia outside of
Gerudo Town, the all-female city in Hyrule’s desert. The screenshots suggested a transphobic punchline about crossdressing, and the game would deliver on the
joke (the quest being a necessary step to completing the game’s true ending). But when the game was released weeks later, players went on to find queer
expression and even joy in the wilds of Hyrule. A crossdressing Link was genuinely embraced among artists, cosplayers, and authors of fan fiction, and queer
expressions were captured in poetry, art and prose.
</item 134>

<item 135>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Viewfinder

Developer: Sad Owl Studios

Where to play: PlayStation 5 and Windows PC

At the heart of Viewfinder is a magic trick that never gets old: You take a photo of the environment and paste that perspective into the game world to create a
bridge or reveal a needed trinket. The experience of seeing reality distorted by your hands so easily is nearly on the level of thinking with Portals for the
first time. You’ll ponder a solution for minutes, sure it’s impossible and that the developers must have made a mistake, before you’re struck by a eureka moment
like a lightning bolt.

The game’s lesson on perspective extends to its narrative, which, much like the photos you use to manipulate the world, contains multitudes. Though it’s told in
fairly typical video game-y audio monologues that you uncover from the game’s trippy environments, the journey is powerful and topical. Just as differing
perspectives can allow for unique solutions, they can also obscure truths that lead us to deny the reality that’s right in front of us.
</item 135>

<item 136>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—Julia Lee

Related September games you might have missed

45. The Talos Principle 2

Developer: Croteam

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Like its predecessor, The Talos Principle 2 tackles grand science fiction ideas, particularly about what it means to be human — a theme thoroughly explored in
this installment of the series set in a post-human society of AI-powered robots that are carrying on human culture and civilization. Also like its predecessor,
The Talos Principle 2 is replete with philosophical commentary and references to famous artists and thinkers. My favorite is a riff on Werner Herzog’s famous
quote about birds: “The enormity of their flat brain. The enormity of their stupidity is just overwhelming.”

But if you’re like me, you’re playing the game because you’re an absolute freak for light refraction, gravity, and geospatial puzzles.
</item 136>

<item 137>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
Recharging Aspect (Zenith in Fractured Peaks) — Each time Chain Lightning bounces off you, gain X Mana

(Zenith in Fractured Peaks) — Each time Chain Lightning bounces off you, gain X Mana Aspect of Control (Sunken Library in Kehjistan) — You deal X% more damage
to Immobilized, Stunned, or Frozen enemies

(Sunken Library in Kehjistan) — You deal X% more damage to Immobilized, Stunned, or Frozen enemies Edgemaster’s Aspect (Oldstones dungeon in Scosglen) — Skills
deal X% increased damage based on Primary Resource when cast, receiving the maximum benefit while you have full Primary Resource

Sorcerer Season 2 endgame build — Firewall

This build is based off of Northwar’s Sorcerer endgame guide at MaxRoll.gg, and is a general endgame guide capable of finding success in all activities.
</item 137>

<item 138>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
All this is wrapped in Munkao’s fantastically disgusting artwork. His vistas and cultural portraits are gorgeous, but when he brings his talents to bear on
feelers and chitin and filth, the results are revolting in the best possible way. Sadly, this is likely the final installment in the ATTI series and unlikely to
be reprinted, so get this book while you can!

Monsterhearts

Figuring out what to talk about proved trickier than I expected. A lot of the things I played this year were playtests or previews for things not out yet, which
would feel more like a humblebrag than a recommendation, or were my own games which were great to play but would feel a bit weird and self-indulgent to suggest
as the “best.”

A really pleasant TTRPG memory I had from this year was playing Monsterhearts for the first time in three years. This was one of the first games I ever played
(for ages afterwards I kept calling playbooks in every game “skins”).
</item 138>

<item 139>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
Here is how you should spend your Skill Points for this build:

Fire Bolt / Enhanced Fire Bolt / Glinting Fire Bolt

Fireball / Enhanced Fireball / Greater Fireball

Potent Warding (rank 1-3)

Devastation

Elemental Dominance (rank 1-3)

Flame Shield / Enhanced Flame Shield / Shimmering Flame Shield

Teleport (rank 1-4) / Enhanced Teleport / Shimmering Teleport

Ice Armor/Enhanced Ice Armor

Glass Cannon (rank 1-3)

Precision Magic (rank 1-3)

Align the Elements

Mana Shield (rank 1-3)

Protection (rank 1-3)

Firewall (rank 1-5) / Enhanced Firewall / Wizard’s Firewall

Inner Flames (rank 1-3)

Crippling Flames (rank 1-3)

Inferno/Prime Inferno/Supreme Inferno

Fiery Surge

Endless Pyre

Combustion

Enhancement slots for Sorcerer Firewall build

For this build,
</item 139>

<item 140>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
What’s more, Larian had two years of player feedback with which to build its new masterpiece. That masterpiece launched in August, and it garnered the kind of
attention that catapults a game from niche interests to widespread acclaim.

Old CRPG fans finally came home, the Mass Effect generation has discovered a new kind of RPG to sink its teeth into, and D&D fans have found an exceptional
digital version of their beloved tabletop game to play alone or with their party in co-op.

Like a good DM, Baldur’s Gate 3 teases out story beats that feel personal to you, cleverly luring you into experiences that seem like they wouldn’t make sense
in anyone else’s campaign. Every act delivers quiet, memorable character moments and anxiety-inducing battles. All of these situations feel organic, allowing
Baldur’s Gate 3 to replicate, perhaps as closely as a video game can, Dungeons & Dragons’ best feature: the intoxicating sense that anything could happen at any
moment.
</item 140>

<item 141>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
Conceited, or Storm Swell (dungeon drop)

: Edgemaster’s (dungeon drop), Conceited, or Storm Swell (dungeon drop) Focus : Edgemaster’s (dungeon drop), Conceited, or Storm Swell (dungeon drop)

: Edgemaster’s (dungeon drop), Conceited, or Storm Swell (dungeon drop) Amulet : Control (dungeon drop)

: Control (dungeon drop) Ring 1 : Prodigy’s (dungeon drop) or Retribution (dungeon drop)

: Prodigy’s (dungeon drop) or Retribution (dungeon drop) Ring 2: Engulfing Flames or X’Fal’s Corroded Signet (Unique)

If you want to get into the nitty gritty of stat priorities, refer to Northwar’s original guide.
</item 141>

<item 142>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
It’s the first heavy-duty chamber LARP I’ve played since the pandemic; it reset my brain and helped me remember what I value in play. Players continuously swap
roles as they play through a very queer Greek myth in which young Orestes returns home and must decide whether to kill his treacherous mother and father-in-law.
Never have I planned a murder with such erotically charged practice stabbing.

Dungeon Crawl Classics

Thilo Graf of AAW Games

I run and play a ton of different RPG systems, but precious few have had such a tremendous and lasting impact on my design and games as Dungeon Crawl Classics
by Goodman Games.

With aesthetics influenced by all-time greats like Leiber and Moorcock, volatile magic, a relatively flat power curve for a d20-based game, and an emphasis on
the skill of the players, as opposed to primarily rewarding the crafting of effective builds, DCC is a joy to run and play.
</item 142>

<item 143>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
Spell Sniper. You learn a cantrip, and the number you need to roll a Critical Hit while attacking is reduced by 1. This effect can stack.

For more information on the classes in Baldur’s Gate 3, consult our overviews on the Barbarian, Bard, Cleric, Druid, Fighter, Monk, Paladin, Ranger, Rogue,
Sorcerer, and Wizard classes. If you’re stumped by the choice, consult our guide on what class to start with.
</item 143>

<item 144>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
If you forge a pact with a fiend, you’ll receive a feature exclusive to The Fiend called “Dark One’s Blessing,” which will grant you four temporary hit points
whenever you defeat a hostile creature.

The Fiend also has two exclusive spells — Burning Hands and Command.

The Great Old One

Those serving The Great Old One are bound to a mysterious being from the Far Realm, who might not even know you exist, The Great Old One will grant you a
feature exclusive to this subclass called “Mortal Reminder,” which will frighten a creature and any nearby enemies after you land a critical hit unless they
succeed a Wisdom saving throw.

The Great Old One also has two exclusive spells — Dissonant Whispers and Tasha’s Hideous Laughter.

The Archfey

If you choose The Archfey as your subclass, your patron is a lord or lady of the fey, a creature from before the time of mortal races.
</item 144>

<item 145>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—PV

7. Street Fighter 6

Developer: Capcom

Where to play: PlayStation 4, PlayStation 5, Windows PC, and Xbox Series X

After getting knocked down — by a self-inflicted punch, no less — with the feeble Street Fighter 5, Capcom has hit the gym and returned stronger than before
with Street Fighter 6. We rightfully called its latest Street Fighter the “ultimate fighting game toolbox” in Polygon’s review; from a robust single-player mode
to solid online modes to a cast of memorable new and returning World Warriors, Street Fighter 6 is Capcom at its most confident.

For newcomers and the lapsed Street Fighter fan wary of jumping into online play, Capcom delivered World Tour mode, a robust, single-player, RPG-lite
beat-’em-up in the vein of Sega’s Yakuza games. In World Tour, players hit the streets of Metro City where, hilariously, everyone in town not only knows how to
fight, but relishes impromptu fisticuffs with strangers. It’s a matter of local pride.
</item 145>

<item 146>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
Swing (rank 1-5) / Enhanced Double Swing / Furious Double Swing

Endless Fury

Ground Stomp (rank 1-5) / Enhanced Ground Stomp / Strategic Ground Stomp

Charge (rank 1-5) / Enhanced Charge / Power Charge

Aggressive Resistance (rank 1-3)

Prolific Fury (rank 1-3)

Steel Grasp / Enhanced Steel Grasp / Fighter’s Steel Grasp

Thick Skin

Defensive Stance (rank 1-3)

Counteroffensive (rank 1-3)

Pit Fighter (rank 1-3)

No Mercy (rank 1-3)

Iron Maelstrom / Prime Iron Maelstrom / Supreme Iron Maelstrom

Duelist (rank 1-3)

Wallop

Concussion (rank 1-3)

Walking Arsenal

Arsenal System for the Double Swing Barbarian build

For this build, you’ll want to take One-Handed Mace in your Technique.
</item 146>

<item 147>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Players take on the role of soldiers and other hangers-on just trying to make it out alive. The heady mix of dice-driven gunplay and a playing-card-style
encounter creation makes it easy to run. But the fun begins even before that with character generation, which uses old school randomized tables to simulate an
entire military career. If you’re looking to get your video gaming buddies around the table for something that doesn’t require a headset or shouting down
pre-teens in a glitchy public lobby, the all-inclusive starter set comes highly recommended.

Project ECCO

It’s a near-impossible task to get a consistent group together, so solo TTRPGs have become my primary method of gaming. However, the barrier for me is finding a
game with a balance of narrative and mechanics that isn’t overwhelmingly crunchy, but also isn’t open-ended to the point of choice paralysis. For me, Project
ECCO found that balance.
</item 147>

<item 148>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
The Merovingian’s wife, Persephone, notes that they are very hard to kill — before she kills one of them with silver bullets. While the twin ghosts get
significantly more screen time in Reloaded, the world of the films gets much more interesting when you realize that they are just two members of a whole
assortment of ghoulies, and a superhuman kung fu god isn’t the only cool thing a character can be in these movies.

The Elder Scrolls: Everywhere

The fantasy of the Elder Scrolls games often presents as very straightforward. With the exception of Morrowind, each of the games starts out as a pretty
up-the-middle fantasy setting, with nary a twist of any kind. But a big reason Elder Scrolls games have an enduring fan base is down to the fact that beneath
the surface, there is always weird shit to find. Like vampires! And in keeping with the open-ended role-playing philosophy the series espouses, you can also
become a vampire — it kicks ass.
</item 148>

<item 149>
How to wake Art Cullagh and lift the Shadow Curse in Baldur’s Gate 3 (Polygon, 2023-12-19T18:16:57+00:00)
Don’t worry if you’re not proficient in an instrument, your character will just dopily pluck away at the strings until Art wakes up.

After Halsin talks to Art, he’ll decide that he needs to peer into another dimension to rescue Thaniel. Follow him to the shore and get ready for a fight. Let
Halsin go into the portal on his own and prepare to defend it. A massive army of undead creatures will appear on the shore and start trying to reach the portal.

You’ll need to hold them off for multiple rounds of combat in order to progress the quest. We recommend Shadowheart here, as she’s able to use Turn Undead
against all of the creatures. Gale is also an excellent choice, as his large AoE abilities like Fireball can take out many of the low health critters at once.

Once you’ve successfully defended the portal for the required time, all of the undead will burn up and Halsin will return from the portal carrying Thaniel’s
body.
</item 149>

<item 150>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
you’ll want to use these spells for your two Enchantment Slots:

Firewall Enchantment

Fireball

Vampiric Powers for Sorcerer Firewall build

Season 2 adds the new Vampiric Powers, which allow you to slot five additional abilities into your character to give you new effects. There are 22 total
Vampiric Powers, and each are class agnostic, meaning they’re not unique to any one class.

Northwar recommends these five Vampiric Powers:

Anticipation

Prey on the Weak

Ravenous

Flowing Veins

Metamorphosis

To slot those powers you’ll need to have these Pacts available on your armor:

9 Ferocity

5 Divinity

4 Eternity

Legendary Powers and Uniques for Sorcerer Firewall build

To make this build work, you’re going to need powerful Legendary Powers and Unique items to augment your build.
</item 150>

<item 151>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
They also get a way to heal themselves and way to get a second attack once per short rest.

At level 3, you get to choose a subclass from Battle Master, Eldritch Knight, and Champion. Battlemasters get a set of Superiority Dice that let you perform
Maneuvers to control the flow of battle and the battlefield. Eldritch Knights add magic into the Fighter’s arsenal. Champions keep it simple with a better
change to deal a Critical Hit (for double damage).

Champion is the best subclass for a Fighter. Consult our Fighter build guide for more details on why, and to see which skills and feats to pick.

Best ranged class for beginners: Ranger

Rangers are agile hunters that focus on Dexterity as their primary Ability. Rangers are an interesting mix of melee, stealth, skills, and magic. That also makes
it harder to get the most out of the class. Rangers get Light and Medium Armors and some of the more basic weapons.
</item 151>

<item 152>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
Best Sorcerer leveling build

This build is based off Lexyu’s Sorcerer leveling guide at IcyVeins, and is purely for leveling: i.e., allocating your 58 skill points between levels 1 and 50.
If you want more detailed information about the item affixes you want to look for on your gear, or which other Legendary powers are great for your build, check
out the original IcyVeins guide.

Best skills for leveling

This Sorcerer build guide is going to see you harness the awesome power of Lightning to speed through the leveling process. There are a few options for Core
skills here, but we’re specifically going to be showing you Lexyu’s Chain Lightning variation. In this build, you’ll also use Frost Bolt, Teleport, Frost Nova,
Lightning Spear, and Ice Armor.

Here are the best skills for a Sorcerer leveling build, organized by the exact order you should purchase them in — bearing in mind that some skills require you
to allocate a number of skill points in the tree in order to unlock them. As such,
</item 152>

<item 153>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Each Domain has different spells, actions, and even proficiencies associated with hit. Broadly, Life Domain focuses on healing, Light emphasizes Radiant and
Fire magic (in and out of combat), Trickery is good for sneaking, Knowledge gets extra Skills out of combat and brain-based spells, Nature is flavored a little
more like a Druid, Tempest is a little more combat and Thunder damage-focused, and War is all about combat.

Light Domain is the best subclass for a Cleric. Consult our Cleric build guide for more details on why, and to see which skills and feats to pick.

Best support class: Bard

Bards are a specialized kind of caster class that focus more on performance and charm than a weighty list of spells. Bards only get Light Armor and focus on
Charisma as their primary stat, so they rarely belong on the front line of a fight.
</item 153>

<item 154>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Most of their magic is nature- or animal-themed and they get Skills to match. What they lack in armor proficiencies — they only get Light and Medium Armor —
they make up for with the ability to shapeshift into a badger, wolf, spider, or cat.

At level 3, Druids pick from the Circle of the Land, Circle of the Moon, and Circle of Spores subclasses. Circle of Land gets you some extra magic and the
ability to cast more spells throughout the day, Circle of the Moon adds a bear to the repertoire of animal shapes you can shift into, and Circle of Spores adds
in some extra fungus- and decay-based magic.

Circle of the Moon is the best subclass for a Druid. Consult our Druid build guide for more details on why, and to see which skills and feats to pick.

Best class for stealth: Rogue

Rogues are Dexterity-based, sneaky fighters. They only get Light Armor, so they have to focus on staying unseen and quick.
</item 154>

<item 155>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Our campaign is called The Heartsguard Saga, and it’s based off Deven Rue’s map of a place called Euphoros. My players are at around level 15 and I frequently
give them a variety of amazing and unique gear that I’ve dreamed up all on my own... which they go on to forget they have, and never use. We used to play in
person, but since the pandemic I run the game virtually online from my house. I put a camera hovering over my gaming mat, and make a labeled grid for the
players so they call out, “Move me from A5 to B10.” During important rolls, I even make my players face their camera toward their dice for added suspense!

Petrana Radulovic, entertainment reporter

I’d wanted to play Dungeons & Dragons since I was in high school, but I never knew how to get into it.
</item 155>

<item 156>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
Wizards don’t get any armor and are limited to just daggers and quarterstaffs (quarterstaves?) in combat, so they’re going to rely on magic to do any damage.

Your Wizard subclass is chosen when you create the character. You’ll choose from eight schools of magic: Abjuration, Conjuration, Divination, Enchantment,
Evocation, Illusion, Necromancy, and Transmutation. Each subclass gets an extra ability themed to the school of magic. Broadly speaking, Abjuration is about
protection and defense, Conjuration is about creating something from nothing, Divination gets to foresee (and change) rolls, Enchantment is about charming and
controlling minds, Evocation shapes and controls spells, Illusion is about trickery, Necromancy controls life and death, and Transmutation focuses on alchemy
and changing the world around you.

Evocation is the best subclass for a Wizard. Consult our Wizard build guide for more details on why, and to see which skills and feats to pick.
</item 156>

<item 157>
Diablo 4 season 2’s biggest draw is its quality-of-life updates (Polygon, 2023-10-04T20:01:00+00:00)
Teleporting to Nightmare Dungeons is one thing, but players will still need to ride their horses around the world if they want to reach events like Helltides
and the new seasonal activity, Blood Harvest. Thankfully, mounts have also been improved in season 2. Horses are now faster, and their dashes will allow them to
break through barricades in the roads. Shely told us that the mounts should be more intelligent as well, and they won’t get stuck on objects in the world as
easily as before.

Two of the other biggest pain points — gems and Renown — are also getting addressed in this season.

The grind to accrue Renown — the resource players get for completing activities in each area — is no longer something players will need to partake in every
season. Much like the Altars of Lilith change in season 1, players who’ve fully unlocked their Renown track with one character will never have to do it again.
</item 157>

<item 158>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
They package these ideas into a giddy satire full of bright and winning performances, pointed jokes aimed at Mattel and the corporate world, terrific casting
(Issa Rae as President Barbie, Simu Liu as one of many Kens, and Kate McKinnon as Weird Barbie are standouts), and endless cultural gags. And then there are the
bright, poppy meta-humor musical numbers, including Ryan Gosling turning “I’m Just Ken” into 2023’s top movie anthem.

Perky, playful, and deceptively caustic, Barbie is one of just a few films (like 1995’s The Brady Bunch Movie and 2007’s Enchanted) that gleefully satirize a
cultural staple while also treating it with real affection. Margot Robbie makes a perfect Barbie, whether she’s in perky-and-plastic mode or slowly revealing
her underlying humanity, as fears of death and dying leak into the endless party of Barbieland.
</item 158>

<item 159>
How to wake Art Cullagh and lift the Shadow Curse in Baldur’s Gate 3 (Polygon, 2023-12-19T18:16:57+00:00)
He’ll tell you the tale of a young man named Thaniel, a Tiefling who is the root of the curse that’s taking over the Shadow-cursed Land.

Now head back to the Last Light Inn and visit the bunks on the first floor, just to the right of the entrance. There’ll be a man named Art Cullagh lying in bed
with a swirly animation above him. Talk to him and he’ll mutter something about Thaniel. Walk through the dialogue and you’ll learn that he needs some kind of
personal item to wake him.

Return to Halsin in camp, and the Druid will decide he needs to see the sleeping man himself. Jump back to the Last Light Inn and talk to Art again, this time
with Halsin’s help. Read Art’s last orders letter and a quest marker near Moonrise Towers will appear. Make your way there.
</item 159>

<item 160>
Rogue Trader’s role-playing embraces the brutality and freedom of Warhammer 40K (Polygon, 2023-12-06T13:00:00+00:00)
I love the characters, the environments, the writing, the lore, and the flow of battles. But I have concerns with the game’s pacing. By the end of the first
chapter, I had leveled up 16 times. Each level offered marginal rewards, like being able to move slightly farther during the character’s turn in combat or
having a higher parry chance when being attacked. A slow drip-feed system means each level feels less important, and even though I’m growing stronger, I don’t
get that sense of long-term satisfaction.

It’s especially frustrating to hit a roadblock like the one at the end of Act 1, where an incredibly tough boss rolls out of nowhere and spanks my crew — and I
can’t leave to go grind experience somewhere else. I eventually found out a way to cheese the fight by focusing on my melee fighters’ positioning, but it took
far too long banging my head against the wall. The victory tasted like ash in my mouth after all that frustration.
</item 160>

<item 161>
The best Warlock subclass, feats, and build in Baldur’s Gate 3 (Polygon, 2023-12-01T22:53:00+00:00)
Minor Illusion Create an illusion that compels nearby creatures to investigate. Poison Spray Project a puff of noxious gas. True Strike Gain Advantage on your
next Attack Roll.

Spells

The Warlock starts with two spells from the Warlock spell list, two of which are exclusive to your subclass.

Baldur’s Gate 3 Warlock Spells Spells Description Spells Description Armor of Agathys Gain 5 temporary hitpoints and deal 5 Cold damage to any creature that
hits you with a melee attack. Arms of Hadar Prevent targets from using reactions. Burning Hands Each flammable target is hit with 3-18 Fire damage. (The Fiend
exclusive) Charm Person Charm a humanoid to prevent it from attacking you. You gain Advantage on Charisma Checks in dialogue. Command Command a creature to
flee, move closer, freeze, drop to the ground or drop its weapon. (The Fiend exclusive) Dissonant Whispers Frighten a creature: it will be easier to hit and
cannot move.
</item 161>

<item 162>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The game is utterly devoted to giving the players the feeling of playing a hero in the Marvel universe with tons of cool powers and power categories based on
key Marvel heroes like Spider-Man and the Hulk. The system is easy, streamlined, and really carries the four-color comic book flavor. Probably one of the
coolest aspects of the game is that while there is an exhaustive list of Marvel heroes and villains at the back of the book, you can create your own hero with
their own power set and use that “bestiary” of heroic and villainous figures as allies and enemies in your own heroic adventures. For those of us who’ve always
wanted to make their own X-Gene Mutant, Spirit of Vengeance, or Spidersona, this is a must-have book that will bring hours of enjoyment.

Masks of the Masks

Superhero comics, for all their many flaws, remain my life’s great passion.
</item 162>

<item 163>
Diablo 4 season 2’s biggest draw is its quality-of-life updates (Polygon, 2023-10-04T20:01:00+00:00)
Previously, players would have to max out their Renown — which all but required doing nearly every dungeon and most side quests in the game — every season in
order to get all available Skill and Paragon Points. Not only is that not the case anymore, but (unlike with the Altars of Lilith carryover) you won’t need to
first log into a character that’s completed the Renown track in order to propagate that data to the rest of your account. Piepiora told us that all of that data
migration should happen without that extra step in season 2.

This is yet another massive 180 on the Renown system from Blizzard in barely five months’ time. When we asked about the massive shift, Piepiora told us that
players simply weren’t having fun redoing the grind every season, hence the move here (as with the Altars last season) to alleviate the pressure on players to
only play “efficiently.”
</item 163>

<item 164>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
As such, you’ll need to unlock new skills before enhancing existing ones:

Frost Bolt / Enhanced Frost Bolt Chain Lightning Glinting Frost Bolt Enhanced Chain Lightning / Greater Chain Lightning Teleport Frost Nova / Enhanced Frost
Nova / Mystical Frost Nova Chain Lightning (rank 2-5) Fireball (rank 1 only for the Enchantment slot) Lightning Spear Glass Cannon (rank 1-3) Devastation
Elemental Dominance (rank 1-3) Coursing Currents (rank 1-3) Elemental Attunement Ice Armor / Enhanced Ice Armor / Shimmering Ice Armor Enhanced Teleport /
Shimmering Teleport Enhanced Lightning Spear Vyr’s Mastery Invoked Lightning Spear / Lightning Spear (rank 2-5) Frost Bolt (rank 2-5) Conduction (rank 1-3)
Electrocution (rank 1-3) Align the Elements Protection (rank 1-3) Icy Veil (rank 1-3) Frost Nova (rank 2-3)

Best Enchantment setup for leveling

The Enchantment
</item 164>

<item 165>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
I played a one-shot with some friends I was reconnecting with and we mostly group game mastered. We played a gang of messy screw-ups who didn’t hugely get
along, my character had traded her old gender to the fae over the summer, and we tried to investigate a potential monster hunter, a NPC most of our characters
found too cool to talk to. There was a gag about someone doing a club remix of “Danny Boy” at a memorial service and the group chat with those friends is still
named “Danny Boyz (The Pipes, The Pipes).”

Mörk Borg

Jasmine Bhullar, writer, content creator, executive producer of DesiQuest

Of the games I delved into this year, although several afforded hours of entertainment, I felt myself repeatedly returning to one in particular. Although Mörk
Borg was released in 2020, it was only in 2023 that I happily stumbled upon it and was able to somehow get a table together to run a game.
</item 165>

<item 166>
Rogue Trader’s role-playing embraces the brutality and freedom of Warhammer 40K (Polygon, 2023-12-06T13:00:00+00:00)
I can chat with the companions between battles, learning more about their pasts. Most of them have deep and dark secrets I can uncover with a little time or
patience, and they have fascinating stories to tell. Abelard, my Senechal, is a guy who sucks morally but will back me to the absolute hilt. I grew to love
hearing about his days in the Imperial Navy, and he was the one guy I felt like I could trust. Augusta, a Sister of Battle, starts as a one-note zealot, but
cracks form in that facade when I learn about her past and doubts. Cassia and Pasqal both represent two sub-factions in 40K, and they have lots to share about
the Navigators and Tech-Priests.

My absolute favorite companion is Marazhai Aezyrraesh, a dark space elf who feeds off the suffering of sentient beings. He’s cruel, depraved, and an absolute
hoot.
</item 166>

<item 167>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I went into Tears of the Kingdom thinking I wouldn’t build much — I’d just follow the story and get through it; I left feeling like a genius engineer, building
all manner of bizarre contraptions (but mostly long bridges) to sail through skies and trundle over mountaintops.

I still catch my breath remembering that first time diving deep into the darkness of the Depths — the amazement I felt upon discovering a whole other world
underneath the one I knew, filled with skeleton horses and gloom-splattered Bokoblins.

And I remember when I realized where Princess Zelda really was… and then, many hours later, learning where she really was.

I never wanted to stop playing Tears of the Kingdom. I did stop, eventually — the year of 2023 in video games has spoiled us all with hearty meals and sweet
desserts — but I never stopped thinking about it. Every now and then, I picked my Switch back up to seek out another Lightroot, or solve another shrine’s
puzzle, until there were none left.
</item 167>

<item 168>
The best Barbarian builds and skills in Diablo 4 (Polygon, 2023-10-19T17:16:31+00:00)
Weapon Master’s Aspect Chest : Aspect of Numbing Wrath (dungeon drop)

: Aspect of Numbing Wrath (dungeon drop) Gloves : Aspect of Anemia (dungeon drop)

: Aspect of Anemia (dungeon drop) Pants : Aspect of Might (dungeon drop)

: Aspect of Might (dungeon drop) Boots : Exploiter’s Aspect

: Exploiter’s Aspect Two-handed Bludgeoning : Aspect of Retribution (dungeon drop)

: Aspect of Retribution (dungeon drop) Two-handed Slashing : Accelerating Aspect

: Accelerating Aspect Dual Wield 1 : Edgemaster’s (dungeon drop)

: Edgemaster’s (dungeon drop) Dual Wield 2 : Aspect of Berserk Ripping (dungeon drop)

: Aspect of Berserk Ripping (dungeon drop) Amulet : Earthquake Aspect

: Earthquake Aspect Ring 1 : Aspect of Berserk Fury

: Aspect of Berserk Fury Ring 2: Aspect of Limitless Rage

If you want to get into the nitty gritty
</item 168>

<item 169>
Rogue Trader’s role-playing embraces the brutality and freedom of Warhammer 40K (Polygon, 2023-12-06T13:00:00+00:00)
The victory tasted like ash in my mouth after all that frustration.

Voidship combat is another aspect that feels clunky and frustrating. Like the squad-based skirmishes, naval encounters are also turn-based, where positioning is
ultra important. Space naval battles should feel tense, but instead, I’m mostly annoyed at having to continually rotate my ship and set up my zones of attack. I
wish I could delegate these annoyances to my Senechal — to delegate the duties of character leveling and ship combat, the better to appreciate all of the things
Rogue Trader is doing so well.

Rogue Trader is a dense, vast game, and much of it has clearly been crafted with love for the expansive lore of the 40K canon. While there are small annoyances
and clunky features along the way, the political intrigue, cast of characters, and moral choices have me hooked.
</item 169>

<item 170>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
The armor she gifted Link, which was once previously for sale in Gerudo Town’s market, is also conspicuously absent, just one of a few pieces of clothing to not
return to the game. Instead, the game’s main quest takes players into a derelict Gerudo Town. Link must again infiltrate their sanctum (now an underground
bunker), but this time he is welcomed as a man amongst the sheltering women. Moving through the now underground settlement, Link is greeted with suspicion and
novelty to the sheltered children who have not seen men before, and he’s treated as a presumed threat for his proximity. Gerudo Town previously rejected
essentialist logics like the idea men are inherently dangerous to women — which undergirds real-world transphobia — but here it simply invokes such beliefs in
much less humorous tones than it did even in Vilia’s quest.

And outside of town, a Hylian man mentions to Link that he’s looking for a black market armor shop that sells voe (Gerudo for “man”) armor.
</item 170>

<item 171>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Guardians of the Galaxy and Suicide Squad director James Gunn and producer Peter Safran are taking the reins of the newly branded DC Studios, and they’re
bringing a long-term plan to DC with them. The new projects on the DC docket are meant to reboot or reshape DC’s best-known heroes, while reaching into some
deeper corners of the DC canon for more obscure characters. And it’s wrapping up the DCEU era, replacing it with just “the DCU,” a mainline continuity that will
exist alongside other DC film and TV universes. Here’s everything DC is currently planning to put in theaters and on TV screens, in 2023 and well into the
future.

[Ed. note: This story only covers Warner Bros.’ DC projects and doesn’t include The CW’s Arrowverse, which is effectively ending in 2023.]

2023

Aquaman and The Lost Kingdom: Dec.
</item 171>

<item 172>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
After more than a decade of going on and on about the “board gaming renaissance,” it’s safe to say that tabletop role-play is finally having its moment in the
spotlight. But while Dungeons & Dragons’ OGL fiasco has clearly lit a fire under many players eager to make a change, the fact of the matter is that a sizeable
cohort of writers and designers have been toiling away at excellent games for years now. Their tireless efforts have yielded a bumper crop of excellent, some
might say genre-defining, TTRPGs. Just like board games, a few modern classics have also cropped up: Look no further than The Quiet Year and The One Ring, both
making their second appearance on this list.

Just as before, Polygon asked nearly two dozen writers, designers, presenters, actors, and personalities from around the world of tabletop gaming to share with
our readers the TTRPGs that made an impact on them and their players this year. Here’s what we found.
</item 172>

<item 173>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
Update (Nov. 17): Checked prices and links for accuracy.
</item 173>

<item 174>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Beleaguered movie theaters got a boost this year from film fans who made an event out of seeing two radically different movies back-to-back: a slyly satirical
movie about a living fashion toy, and a heavy, grim historical drama about the father of the atomic bomb. While Barbie and Oppenheimer do have a clear theme in
common, they’re still radically different movies. But the way they collectively dominated the 2023 box office and the cultural discussion is a strong reminder
that regardless of tone or topic, a great story, told passionately, stands out. Cinephiles can be drawn to just about any movie in any genre, if it’s well
crafted and engaging, no matter what kind of fruit it is.

Here at Polygon, we have pretty eclectic collective tastes: Some of us are hungriest for action, horror, epic fantasy, or challenging science fiction, while
some of us prefer complicated drama or dark neo-noir, and others are drawn to musicals, comedy, animated adventures, and other lighter fare.

Our best-of-the-year list reflects that range.
</item 174>

<item 175>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
There’s a lot of overlap in the classes — especially as you level up. And that means there’s no easy way to say one class is best (or even better). Instead,
focus on what you want to do (or how you want to do it), and go from there.

We’ll list them all below ranked (subjectively) by how difficult they are to play. We’ve put the caster classes toward the more difficult end simply because
they’ve got more to manage with their spells and spell slots — punching things is easier than memorizing spells.

Best melee class for beginners: Fighter

Nothing against Fighters here, but they’re the easiest class to wrap your head around. You’re not going to need to manage spells or Ki Points. Instead, you’ll
see a baddie and then you’ll stab said baddie.

Fighters start out as a very straightforward melee class. With high strength, they get all armors and shields, and choose a method of combat to focus on (and
get buffs to).
</item 175>

<item 176>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
At the risk of diminishing its accomplishments, I’m going to make a comparison that should cut to the quick for interested parties: This is the most A Short
Hike-alike that I’ve discovered yet, and I’ve been chasing that singular high for years. So if you have a lazy weekend afternoon and want to spend it playing —
not gaming, but playing, in the joyous, unstructured sense of a day in the park — I can’t recommend this li’l game enough. —Chris Grant

Related Lil Gator Game has the heart of Wind Waker and the adventure of Breath of the Wild

34. Starfield

Developer: Bethesda Game Studios

Where to play: Windows PC and Xbox Series X

Starfield had so much to prove, it’s easy to lose sight of what it accomplished: top-tier world-building, a fantastically customizable ship builder, and
Bethesda’s most engaging combat to date.
</item 176>

<item 177>
Early impressions of Google’s Gemini aren’t great (TechCrunch, 2023-12-07T16:12:30+00:00)
Bard on 3 tries(Second Video). pic.twitter.com/cYd9hepcgT — Edison Ade (@buzzedison) December 6, 2023

Just tested Google's Bard with Gemini Pro update. No bugless snake game on 1st try; reported, asked to fix—couldn't. Tried ChatGPT 3.5 free version, got correct
bug-free code on the first attempt! 🚀🐍 #ChatGPT #Bard #Gemini pic.twitter.com/WQfilgG21D — N KIRAN KUMAR (@NKIRANKUMARS1) December 6, 2023

And, as with all generative AI models, Gemini Pro isn’t immune to “jailbreaks” — i.e. prompts that get around the safety filters in place to attempt to prevent
it from discussing controversial topics.
</item 177>

<item 178>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—M. Myers

18. Shadow Gambit: The Cursed Crew

Developer: Mimimi Games

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Shadow Gambit: The Cursed Crew may very well be the most bittersweet entry on this list. It is, for my money, one of the best games to be released in 2023. It
is also the swan song of Mimimi Games, one of the most underappreciated studios making games throughout the last decade. Mimimi announced its planned closure
only two weeks after releasing its final game. This makes The Cursed Crew its swan song. It is also the team’s magnum opus.
</item 178>

<item 179>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
You play as a broody Clive Rosfield, a young man whose life’s work is to protect his little brother, Joshua. The story begins when Clive’s life takes a turn for
the worse and he vows to destroy the monster who ruined his and his family’s legacy.

Developed by Creative Business Unit III, Square Enix’s internal team behind the MMORPG Final Fantasy 14, 16 leans into patchwork territories of fantasy genre
fare. There is palace intrigue, a whole lot of sex, and endless war between nations. But the developers then sprinkle in Final Fantasy elements like mother
crystals, dazzling kaiju fights between summons (known as Eikons in this iteration), and of course, Chocobos.

The quality of the story in this long and linear character-driven RPG waxes and wanes, but the action combat is among the best I’ve ever played. The gameplay
grips you from the very beginning as Clive smoothly dashes, parries, and swings his giant sword and varied magic with a dazzling amount of style.
</item 179>

<item 180>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
But the fresh grand dame of my tabletop world is Triangle Agency, a gleaming, razor-sharp new TTRPG that feels like a cross between The X-Files, Annihilation,
and playing Control with the Robert Anton Wilson mod turned on.

In Triangle Agency, you are super-abled agents investigating and stopping ontological anomalies from destroying reality, with mechanics that feel like the
platonic ideal mix of analytic crunch and grand narrative weirdness. And my god, it is gorgeous, with jaw-dropping art and design that puts it on the same shelf
as Wanderhome and Mörk Borg. The full game ships early in 2024, but you can get the digital rules and start playing right now, for the low, low price of
“whatever you think is appropriate.”

Twilight: 2000

Charlie Hall, senior editor, tabletop

I firmly believe that tabletop role-play should always take into account the audience that sits down at the table to play. That’s part of the reason why I hate
best-of lists for this particular category of games in particular.
</item 180>

<item 181>
Rogue Trader’s role-playing embraces the brutality and freedom of Warhammer 40K (Polygon, 2023-12-06T13:00:00+00:00)
He’s cruel, depraved, and an absolute hoot. Yes, he may flay a few too many people for my tastes, but he’s the best companion to bring to a party.

In the grand scheme of things, this is one of the most complete and detailed explorations of the 40K universe you can find. The game is an homage to the
Warhammer 40K RPGs from Fantasy Flight Games, including Rogue Trader and Dark Heresy. I spent years as a teenager and young adult poring over these sourcebooks
(which Rogue Trader is inspired by), learning more about the tiny details of life in the Imperium. Developer Owlcat Games has paid the same attention to every
detail of the Koronus Expanse. I delve into ancient facilities staffed by tech-priests of the Machine God, the hostile xenos city of Commorragh, or massive
cities built to honor the God-Emperor of Mankind.
</item 181>

<item 182>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Sun’s Hatbox is about a hat delivery person (or maybe it’s just a blob with legs?) that takes their job way too seriously. At the beginning of the game, a
customer’s package gets stolen and whisked away to a nearby towering castle. Despite the client’s apathy toward a single missing hat, the delivery company,
named Amazin, proceeds to set up an entire subterranean paramilitary operation beneath the poor customer’s home.

As its premise suggests, this pixelated 2D roguelite leans into the absurd. Part Metal Gear Solid 5, part Spelunky, you undertake missions where you blast away
enemies and kidnap them for your own operation, all while slapstick action unfolds. While on a mission, anything from a desk lamp to daggers is fair game for a
weapon. In between fights, you expand your base, where you manage a staff of brainwashed blob-people. It’s fast, frenetic fun, and especially enjoyable to share
with friends in co-op. —Ana Diaz

49.
</item 182>

<item 183>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And then I’d just wander, collecting ingredients, talking to Great Fairies, imagining the next adventure.

Tears of the Kingdom feels like someone holding my hands very close as they lean in to whisper, with eyes twinkling, “Can I tell you something?” The ride was
wild; I laughed, I cried. And I can’t wait for the next time, when it’s completely different. —M. Myers
</item 183>

<item 184>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Cannot recommend enough.

The Monster Overhaul

The Monster Overhaul, by Skerples, reimagines not just the monsters, but the very notion of what a bestiary can and should be. The book is divided into 20
categories, each containing 10 critters that hew to a theme. The categories are unusual: There is “Dragons,” of course, but also “Summer” and “A Wizard Did It.”
“Summer” monsters include the Froghemoth and Pyromancers. Some of these may sound similar to classic D&D monsters, others are entirely new. Tables galore help
build and flesh out encounters. “Summer” has a set of generic swamp hexes; other entries have lairs and dungeons. There is an entire flowchart table for
populating a megadungeon. Every page of this book is designed to make the reader think about monsters, how to make them feel new, or to recontextualize them, or
to simply subvert player expectations.
</item 184>

<item 185>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Octopath Traveler 2 leaps across that boundary. In place of the original game’s repetitive level design, monotonous narrative structure, and sometimes awkward
characterization, the sequel demonstrates an expert ability to challenge your expectations at every turn. Yes, your general goal is still to recruit eight
playable characters (hence the name) and follow each of their separate plot threads to their respective conclusions, participating in turn-based battles and
side quests along the way. But said plots vary greatly from character to character, and if you so choose, you can see a handful of characters through several
major plot points before recruiting the whole gang. Octopath Traveler 2 finely toes the line between that comfort food-esque repetition of the best JRPGs, and
the subversive nature of great genre storytelling. —M. Mahardy

12. Dave the Diver

Developer: Mintrocket

Where to play: Nintendo Switch and Windows PC

You could describe Dave the Diver as a fishing game and a restaurant management simulator, and that’d be correct.
</item 185>

<item 186>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
It feels forbidden somehow, even as it’s obviously harmless.

But Dixon also captures something ephemeral and nostalgic about what it’s like to be in a niche online community and group chat, and the magic of making
discoveries in those spaces. On an increasingly centralized internet, that experience has become rare, and I miss it.

Exquisite Biome

Everest Pipkin, game and software developer

I’ve heard Exquisite Biome described as “Spore for the kitchen table,” and if that isn’t a great pitch I don’t know what is.

Coming from Caro Asercion (game designer) and Si Sweetman (illustrator), Exquisite Biome is in the world-building TTRPG tradition, but it focuses specifically
on ecological biomes and the creatures that populate them. Through short generative prompts tied to a deck of playing cards, you build and witness the lives of
animals far beyond the edge of our own world. Playing Exquisite Biome feels a little bit like being David Attenborough on an alien planet.
</item 186>

<item 187>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The Quiet Year

Em Friedman, associate professor of English at Auburn University and Polygon contributor

Look, The Quiet Year appeared not once but twice on last year’s roundup, I know. Jay Dragon praised its elegance and Keerthi Sridharan noted the way their game
group used it as a prologue (as Friends at the Table and The Adventure Zone have popularized), and it’s a standard early on in my TTPRG class. But for me it was
the standout game of this year because after running it for my niece (then 4) and nephew (8), my nephew asked that I run “the skulls game” for his entire class.
While not intended for a dozen grade schoolers, it turns out the mechanics of The Quiet Year — which ensure everyone gets to have their turn unimpeded by the
commentary of others, ritualizes dissent and discussion, as well as having a glorious sheet of blank paper to draw the zombie chicken monster friend of your
dreams — turned out to be a perfect framework to imagine how to work together.
</item 187>

<item 188>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
Many players have celebrated The Legend of Zelda: Breath of the Wild for the space it made to find queer expression in Hyrule. Its story provided just enough
possibility space for players to explore in ways that did not conform to its developers’ intent. But stepping into Hyrule Field again in Tears of the Kingdom, I
felt much more constrained.

Players have been looking for gender in this generation’s iteration of Link since before Breath of the Wild released. Donning his tunic’s now iconic champion
blue, Link’s androgyny in the game’s very first teaser trailer back in 2014 stirred mainstream audiences to scrutinize the player character’s presumed gender.
And as early as that had come into question, so too did the character’s entire identity. The idea of a female Hero of Time simmered. And if the character shown
wasn’t Link, then maybe it was a playable Zelda.
</item 188>

<item 189>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It is also the team’s magnum opus.

Set in a tropical world of zombie pirates, religious fanatics, and talking ships, The Cursed Crew sees you traveling freely across an archipelago as you revive
your undead crew, deploy them on dioramic worlds constituting some of the finest level design in video games to date, and dispatching enemies with a mixture of
tactical stealth and supernatural abilities. Taken at a distance, this mixture is undeniably niche. But seen up close, The Cursed Crew is as potent a creation
as we’ve seen since 2016’s Shadow Tactics: Blades of the Shogun or 2020’s Desperados 3, which respectively established and cemented the studio’s brilliant
design chops. I’ll miss Mimimi — but I can’t imagine a better farewell. —M. Mahardy

17.
</item 189>

<item 190>
How to wake Art Cullagh and lift the Shadow Curse in Baldur’s Gate 3 (Polygon, 2023-12-19T18:16:57+00:00)
The Druid will ask you to come back to camp and talk. Meet him there and he’ll finally offer to join your crew to finish rescuing Thaniel.

Finish Thaniel’s quest to lift the curse

Just because you have Halsin in your crew doesn’t mean you can relax, or that the Druid doesn’t have more work for you to do.

In order to remove the curse, you’ll need to find Thaniel’s other half: Oliver, an obnoxious boy who likes playing hide and seek in the middle of the cursed
lands. You can find his little house to the east of Last Light in an area called “House in Deep Shadows” on the map.

When you find him, Oliver will ask to play hide-and-seek. Oblige him and look around until you perceive his location. He’ll get mad and try another game where
he hides again and summons some wraiths to chase you.
</item 190>

<item 191>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Thankfully, in the doldrums of 2020, someone I knew knew someone who knew someone (that’s literally what the connection was) who was interested in running a
game. That kicked off my D&D career, but was this year that everything finally clicked in my brain and it went from a hobby I enjoyed to one that I spend every
free minute of my spare time thinking about.

Part of it is finally having reliable groups. After some initial shuffling of members, in 2023 I’ve been blessed to have not one but two separate D&D groups,
both with enthusiastic members who are committed to at least trying to meet regularly. And yes, part of it is Baldur’s Gate 3, which helped me to understand
some of the more complicated D&D mechanics and just generally made me very excited about combat in a way I never was before.

I’ve still yet to actually have a game in person! My groups are spread out across North America, but I’m hoping to manifest an in-person session soon.
</item 191>

<item 192>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It’s a time in your life where you feel so, so much. You can see that earnestness in the teenage experience where everything is a big, huge issue — sometimes to
the point of cringe — tied up in that big, global issue of the meteor that’s looking to destroy everything. —N. Carpenter

Related August games you might have missed

40. World of Warcraft Classic

Developer: Blizzard Entertainment

Where to play: Mac and Windows PC

Something very, very interesting started to happen in the retro version of WoW this year. While Blizzard has been content to march one half of the game’s
community forward through its history of expansions, it’s started to come up with creative ways to keep the other half — the half that wants to stay in the game
as it was at launch — engaged.

The first of these was Hardcore, a brilliant permadeath mode that instantly made this aging game both more dangerous and more social, resurrecting the spirit of
its 2004 servers.
</item 192>

<item 193>
How to choose the best class for you in Baldur’s Gate 3 (Polygon, 2023-12-18T17:14:20+00:00)
They only get Light Armor, so they have to focus on staying unseen and quick. Their weapons tend to be simple and focus on ones that have the Finesse type —
meaning you can add your Dexterity modifier instead of your Strength. All Rogues get to use Dash (double movement), Disengage (don’t provoke Opportunity
Attacks), and Hide as Bonus Actions. They also get Sneak Attack combat actions that let them deal extra damage whenever they have Advantage.

Level 3 Rogues choose from the Thief, Arcane Trickster, and Assassin subclasses. Thief Rogues get an extra bonus action, Arcane Tricksters mix in magic, and
Assassins get advantages over surprised or unprepared enemies.

Thief is the best subclass for a Rogue. Consult our Rogue build guide for more details on why, and to see which skills and feats to pick.

Best class for melee and magic: Paladin

Paladins start out mixing in (Divine) magic with their melee abilities. They’re the most magic-focused of the melee classes.
</item 193>

<item 194>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
Instead, users will automatically be switched to models based on the prompt.

ChatGPT officially gets web search

OpenAI has formally launched its internet-browsing feature to ChatGPT, some three weeks after re-introducing the feature in beta after several months in hiatus.
The AI chatbot that has historically been limited to data up to September, 2021.

OpenAI integrates DALL-E 3 into ChatGPT

The integration means users don’t have to think so carefully about their text-prompts when asking DALL-E to create an image. Users will also now be able to
receive images as part of their text-based queries without having to switch between apps.

Microsoft-affiliated research finds flaws in GPT-4

A Microsoft-affiliated scientific paper looked at the “trustworthiness” — and toxicity — of LLMs, including GPT-4.
</item 194>

<item 195>
The best Sorcerer builds and skills in Diablo 4 (Polygon, 2023-10-18T21:43:17+00:00)
Northwar recommends these items:

Helm : Shared Misery (dungeon drop) or Godslayer Crown (Unique)

: Shared Misery (dungeon drop) or Godslayer Crown (Unique) Chest : Snowveiled (dungeon drop) or Raiment of the Infinite (Unique)

: Snowveiled (dungeon drop) or Raiment of the Infinite (Unique) Gloves : Edgemaster’s (dungeon drop), Conceited, or Storm Swell (dungeon drop)

: Edgemaster’s (dungeon drop), Conceited, or Storm Swell (dungeon drop) Pants : Disobedience (dungeon drop)

: Disobedience (dungeon drop) Boots : Ghostwalker (dungeon drop), Bounding Conduit (dungeon drop), Flickerstep (Unique)

: Ghostwalker (dungeon drop), Bounding Conduit (dungeon drop), Flickerstep (Unique) Wand : Edgemaster’s (dungeon drop), Conceited,
</item 195>

<item 196>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
OpenAI plans to open up access to new developers by the end of July.

In the future, OpenAI says that it’ll allow developers to fine-tune GPT-4 and GPT-3.5 Turbo, one of the original models powering ChatGPT, with their own data,
as has long been possible with several of OpenAI’s other text-generating models. That capability should arrive later this year, according to OpenAI.

June 2023

ChatGPT app can now search the web only on Bing

OpenAI announced that subscribers to ChatGPT Plus can now use a new feature on the app called Browsing, which allows ChatGPT to search Bing for answers to
questions.

The Browsing feature can be enabled by heading to the New Features section of the app settings, selecting “GPT-4” in the model switcher and choosing “Browse
with Bing” from the drop-down list. Browsing is available on both the iOS and Android ChatGPT apps.
</item 196>

<item 197>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 197>

<item 198>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
All that, and it fits in my pocket.

What Dust Remains

Danny Quach, Digital Thiccness, TTRPG writer, designer, and performer

Despite my generally sunny disposition, big smile, and boisterous laughter (as well as being deemed the internet’s emotional support himbo), I love all of my
emotions — the good, bad, and ugly. I love emo/screamo/post-hardcore music and exploring the darkness through lyrics. I love the gothic and macabre, finding
comfort in losing something you once had. I love horror movies and the inherent queerness of being an outcast being pushed to their limits. And I love games
that explore themes of melancholy and loss. Enter: What Dust Remains by 2022 Diana Jones Emerging Designer award winner Bianca Canoza — aka Momatoes.
</item 198>

<item 199>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
You can even wear them as mourning jewelry.

This Pathfinder 2nd edition-compatible setting has been as enchantingly addictive as the fictional ichor that propelled Ourichor into the renaissance era that
the project is named after. While there are only two exquisitely illustrated supplements on creatures and equipment available currently, I recommend those with
a love of the unusual to keep an eye out for more in the years to come, such as the upcoming Paragons of Luminant Age that introduces NPCs and explores their
motives through the four moons.

Marvel Multiverse Role-playing Game

As a role-player, I’ve spent a lot of time looking for a good lightweight superhero RPG. I’ve tried quite a few but had yet to find one that really hit the mark
for me until I tried Marvel Multiverse Role-playing Game. I have to say, I was initially dubious about this game but it has blown me out of the water.
</item 199>

<item 200>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
I can’t recommend it enough. Grab a copy of the PDF, turn down the lights, and start mapping your own haunted house!

The Luminant Age

I became an immediate fan of Luminant Age after being invited to be a contributor. What caught my eye at the start was the Four Humanities ancestries named
Blood, Clay, Silk, and Horn. This year, many of my Thursday mornings have been a whirlwind of weird as our playtest party encounter teleporting flickrats, heal
via esseweaving, and get hunted down by cultists in stryx bonemasques. The city we’re in, Ourichor, is built on giant oil-rig-like platforms in the open ocean.
There are no sun nor stars, but three moons... that you’re allowed to see.

Also, did I mention the predominant religion featured, the Angelites, memorialize their dead by preserving their eyeballs? You can even wear them as mourning
jewelry.
</item 200>
=== END ITEM id=4eb8079c11d9361f ===
