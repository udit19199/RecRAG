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

=== ITEM id=ab177f2989d42ace ===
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
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Yes, but its hydrating powers are well known. If you’ve got a skincare aficionado in your life, trust me, they’ll thank you.

is viral all over skincare TikTok and discounted to a mere $13.99. Is it a lil’ icky? Yes, but its hydrating powers are well known. If you’ve got a skincare
aficionado in your life, trust me, they’ll thank you. Hasbro’s Jenga: Super Mario Edition is selling for $14.99 ($7 off) at Amazon. The unique twist on the
classic block building game has you trying to scale the tower as Mario, Luigi, Peach, and Toad to defeat Bowser.

Verge merch Black Friday sale $ 21 $ 30 30 % off $ 21 $ 21 $ 30 30 % off Our merch store is running a Black Friday / Cyber Monday sale with 30 percent discounts
on all shirt designs, 40 percent off on mugs, and more.
</item 1>

<item 2>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And if you just enjoy a good yarn and have access to basically any screen and $15, then you’re a perfect mark too. It runs as well on console and PC as it does
on iOS and Android, so don’t fret about where you play, just do so and soon! Before Square Enix stops investing in all these oddities. —Chris Plante

22. Marvel’s Midnight Suns

Developer: Firaxis Games

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

[Ed. note: Marvel’s Midnight Suns was released in 2022, but it just barely missed the cutoff for our best video games of 2022 list, so it’s eligible for our
2023 awards.]

I know what you’re thinking: Another licensed Marvel game? Come on, right? But hear me out. I played Marvel’s Avengers, too, and this isn’t that.
</item 2>

<item 3>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
The second level of Super Mario Bros. Wonder is a musical. Or, to be precise, it can be a musical. Whether or not the universe breaks into song depends on which
words of the title “Super Mario Bros. Wonder” you prefer.

If you’re here for the “Super Mario Bros.” of it all, this level (and every level) can be enjoyed as a loyal continuation of the plumber’s work in the 2D
platformer genre that has maintained a healthy and consistent cadence since the series debuted in 1985. Dash from left to right, jump over pits, concuss
enemies, collect the occasional power-up, and after a few minutes of adventuring ever eastward, leap onto the flagpole that ends one level and unlocks the next.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences.
</item 3>

<item 4>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$30 at Amazon (physical)

Mario + Rabbids Sparks of Hope $ 30 $ 60 50 % off $ 30 $ 30 $ 60 50 % off Mario + Rabbids Sparks of Hope is an excellent turn-based strategy game that pairs
classic Mario characters with the chaotic Rabbids for an encore performance. $30 at Amazon

Mario Golf: Super Rush on the Switch is selling for $39.99 ($20 off) in either physical cartridge or digital form at Amazon.

on the Switch is selling for $39.99 ($20 off) in either physical cartridge or digital form at Amazon. Super Mario Maker 2 for the Nintendo Switch is also $39.99
($20 off) at Amazon for the physical or digital versions. Enjoy some of the most punishing Mario levels in existence (care of the vibrant community’s
user-created stages) for the lowest price around.
</item 4>

<item 5>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
However, it likely won’t be the last opportunity for you to save. As someone who’s been covering deals for The Verge and Polygon for years, I’m shocked by how
often I see these low prices, often spoken of as if they’re a flash in the pan, extending through much of December. That said, it’s more likely that price cuts
on products you want can go by unnoticed unless you’re tracking deals yourself.

Track deals yourself

We love to tell you about great deals. But there’s a limit to the kind of products that we write about, and the ones that we see. If you’re not comfortable
leaving it up to the chance that we’re going to tell you about price cuts on the products you really want, you have the power to track deals with relative ease.

If you only shop on Amazon, CamelCamelCamel remains one of the best tools for tracking price changes and history for products.
</item 5>

<item 6>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
Then you have Best Buy’s My Best Buy Plus and Total memberships, costing $49.99 and $179.99, respectively. As for what each offers, check out Best Buy’s page
that spells it all out. This page details all of the exclusive deals, which can help you quickly recoup the cost of the membership.

Amazon Prime members get free games and DLC all year

Amazon offers freebies for Prime members ’round the calendar year, not just during the holiday months. Those offerings expire over time and new ones are added,
and Amazon’s suite of giveaways has improved over time.

We collect all of the latest free games and DLC that Amazon is giving away right here. To give you a taste, Rage 2, Star Wars: Knights of the Old Republic, and
Doom 3 are some of what’s up for grabs right now.

You’ll get price matching if you shop at the right time

Some major retailers are ensuring price protection on purchases right now.
</item 6>

<item 7>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
The Lego games are always a great laugh, and they have reliable couch co-op modes (see also: Lego Marvel Super Heroes 2). They’re accessible, family-friendly,
and give a silly spin to some of the most recognizable films of our time. The Skywalker Saga is no different, with Lego versions of a whopping nine movies from
the behemoth franchise and 200-plus minifigs to unlock.

A silly collaboration between Nintendo and Ubisoft became one of the sleeper hits of its release year. This squad tactics game pairs Mario and friends with
their own doppelganger Rabbids against a veritable sea of evil Rabbids. While local co-op is limited to five specific challenges — so we wouldn’t recommend
buying it specifically for co-op play alone — these levels are especially fun. Working together changes the tactical dynamics.

Crypt of the Necrodancer is the perfect combination of dungeon crawler and rhythm game — with some sweet tunes, to enliven the whole experience.
</item 7>

<item 8>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
Update (Nov. 17): Checked prices and links for accuracy.
</item 8>

<item 9>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $119.99 Amazon Best Buy

8BitDo SN30 Pro (Special Edition) The 8BitDo SN30 is more than a small controller best suited for tiny hands. It also oozes nostalgic vibes to make you feel a
bit of what mom and dad did while playing the original SNES — albeit, with modern games on PC or the Nintendo Switch. What’s more, its see-through color schemes
are sure to entice just about everyone, regardless of what year you were born.

Price: $44.99+ Amazon Walmart 8BitDo

Nintendo Switch Lite (Isabelle’s Aloha Edition) The Steam Deck may have ushered in a new era of handheld gaming, but it’s a bit pricey and overbearing for a
child. That said, there’s still no substitute for the simplicity of Nintendo’s Switch Lite and its travel-friendly 5.5-inch display.
</item 9>

<item 10>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
In early 2022, Valve released my favorite video game console. But even I had some gripes. With the Steam Deck, I could — for the first time — play the bulk of
my sprawling collection of video games wherever I’d like. But I tended to bundle it with a huge portable power supply. I also couldn’t quite shirk how much
better games looked on our family’s OLED TV.

And yet, for me, an adult with limited time to play video games alone in a quiet room, nothing could beat the Steam Deck’s freedom. Barring the occasional
diversion, Valve’s handheld PC had served as my preferred gaming option ever since I published our review. Then, last week, the Steam Deck OLED arrived. It’s as
if the Steam Deck team collected a laundry list of complaints about the original, then responded to all of them one by one.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences.
</item 10>

<item 11>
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
</item 11>

<item 12>
The best portable chargers for your gear (Polygon, 2023-11-17T13:10:12+00:00)
In terms of tablets, picking either of the two power bank options we recommend below should be a good fit for what you may have. For reference, all iPads
currently ship with 20 W power adapters, and so far, tablets from other manufacturers like Samsung and Amazon haven’t deviated far from that charging speed.

Whichever you choose, it never hurts to get some extra USB-C-to-USB-C cables. You can get this two-pack at Amazon for $15.99, so you can keep one at home and
then put the other in a bag you bring around during everyday travels.

Best power bank for your Switch

The Nintendo Switch console with detachable Joy-Cons can receive a maximum of 18 W through its USB-C charging port (the Switch Lite is slightly less demanding).
So, the very same compact power bank we recommend for phones and tablets can be used to charge your Switch.

Same note as before: We suggest buying more charging cables than you’ll immediately need (stow one permanently in the bag you frequently use).
</item 12>

<item 13>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It streams in 4K, supports HDR color, and is compatible with Alexa.

Games and gaming accessories

Mass Effect Legendary Edition $ 12 $ 60 80 % off $ 12 $ 12 $ 60 80 % off A compilation of the first three Mass Effect games repackaged and optimized for 4K with
reduced load times, improved performance, and various gameplay tweaks. $12 at Amazon (Steam code)

Samsung Evo Select microSD card (512GB) $ 25 $ 35 29 % off $ 25 $ 25 $ 35 29 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $25 at Amazon

Staff favorites and miscellaneous tech

ChomChom pet hair remover $ 20 $ 32 38 % off $ 20 $ 20 $ 32 38 % off The ChomChom is a reusable cat and dog hair remover that works great for furniture.
</item 13>

<item 14>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
wasn’t consigned to the newcomers, though. Larian Studios, fresh off two years of early-access development and riding the reputation it had garnered from
Divinity: Original Sin 2, saw fit to release a role-playing game in which you can kill off nearly every main character the moment you meet them. Remedy
Entertainment — let’s be honest, this group has always been strange — made a sequel that’s equal parts horrifying, hilarious, fun, and fabulous. And Nintendo?
Well, Nintendo had another banner year. That’s no surprise. The real surprise? It finally let go, and let players toy with the digital molecules of its most
revered series. More on this below.

As the year comes to a close, it’s intoxicating to see developers of all sizes, in every genre, with every tier of budget, mining the depths of interactive
design, branching this way and that as they follow their respective veins of gold. They’re nowhere near the bottom of that particular expanse, of course — and
that’s a heartening thought.
</item 14>

<item 15>
The best portable chargers for your gear (Polygon, 2023-11-17T13:10:12+00:00)
If you buy something from a Polygon link, Vox Media may earn a commission. See our ethics statement .

Your time — and money — is precious. Polygon’s What to Buy has rounded up the best in gaming hardware, entertainment, tabletop, merch, and toys, and how to get
them for the best value, so you spend less time shopping and more time enjoying.

A power bank, also commonly referred to as a portable charger, is an essential purchase for anyone who’s on the go with a phone, tablet, or a gaming handheld
like a Nintendo Switch or a Steam Deck. It lets you recharge your precious gadgets one or more times via a USB connection, so you can keep talking, texting, or
gaming throughout the day.

Power banks range in price depending on a few factors: how compact it is, what kind of ports it has, how much battery capacity it contains (typically measured
in mAh), and how quickly it can recharge your devices.
</item 15>

<item 16>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It delivers on the promise of building a hacker-samurai in a neon-infused open world replete with futuristic heists, daunting choices, and striking characters.
Phantom Liberty and Patch 2.0 may not completely erase the memory of CD Projekt’s initial botched release, but they come pretty damn close. Three years after we
first set foot in V’s shoes, Cyberpunk 2077 has finally justified the hype. —M. Mahardy

14. Dead Space

Developer: Motive Studio

Where to play: PlayStation 5, Windows PC, and Xbox Series X

With The Last of Us on HBO and Resident Evil 4 back in the conversation, it’s already a banner year for survival horror. Motive Studio’s Dead Space remake is no
exception. Following in the footsteps of Capcom’s aforementioned title, the original Dead Space brought the third-person-action focus of Resident Evil 4’s
formula to a deteriorating ship in outer space.
</item 16>

<item 17>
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
</item 17>

<item 18>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $79.90+ Amazon Walmart BuddyPhones

The Super Mario Bros. Movie – Van Playset It’s been a big year for Mario. Nintendo’s lovable Italian has a new movie and a new Nintendo Switch game in Super
Mario Bros. Wonder. If the tykes still can’t get enough of everyone’s favorite plumber, however, then the Super Mario Bros. Movie Van Playset may scratch that
itch — that is, until it’s time to rewatch the movie for the 100th time.

Price: $9.99+ Amazon Walmart GameStop

Kindle Kids (2022) The latest Kindle Kids offers young readers a sharp 6.2-inch display with adjustable front lighting, USB-C charging, and a battery that can
last for weeks on a single charge. The best part of Amazon’s kid-ified ebook reader, however, is that it’s ad-free and comes with a two-year warranty against
accidental damage, not to mention access to a ton of age-appropriate content.
</item 18>

<item 19>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
This Switch remaster includes both Portal and Portal 2, seminal games well worth the revisit. You’ll explore and solve puzzles by using a portal gun;
experimenting within the game’s physics is even more fun with a friend in tow. (Plus, when playing local co-op, the number of portals that can be placed is
doubled.)

Congrats, you are the new CEO of a large corporation, and your wisdom is required to help employees stay on task. Good Job! has a lot in common with Untitled
Goose Game. In this isometric game, you’ll be given a list of tasks — like bringing a projector into the conference room. But no one said you couldn’t do it by
launching it like a projectile through the window.

This Wii U game’s Switch port is full of charm. Play together in local co-op as Captain Toad and Toadette, and explore and solve your way through a series of
bite-size puzzles.
</item 19>

<item 20>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
That’s a whole lot of four-player co-op arcade brawling for not a lot of money.

Consoles, controllers, and accessories

Hallmark’s Nintendo Entertainment System Console Ornament is on sale for $16.16 (about $4 off) at Amazon. The tiny NES replica has a little copy of the Super
Mario Bros. in it, and when you press its power button, it lights up and plays the classic Mario theme with sound effects.

Microsoft Xbox Series X $ 400 $ 500 20 % off $ 400 $ 400 $ 500 20 % off The Xbox Series X is Microsoft’s flagship console, serving as its most powerful (and
biggest) option. While the Series S is aimed at smooth 1440p performance and takes a disc-less approach, the $500 Series X is focused on fast 4K gameplay.
</item 20>

<item 21>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Not only will these memberships grant him access to free digital titles but they also come with perks such as online multiplayer and cloud-based saves, among
other incentives.

If your giftee is a PlayStation 4 or PlayStation 5 owner, a membership to PlayStation Plus grants them access to free titles and discounts every month, lets
them play games online, and allows them to access cloud-based backups. PlayStation Plus memberships start at $9.99 a month, and you can subscribe directly via
PlayStation or buy a three-month subscription with a PlayStation Plus gift card, which is available at Amazon, Best Buy, and Target for $30.

grants them access to free titles and discounts every month, lets them play games online, and allows them to access cloud-based backups. PlayStation Plus
memberships start at $9.99 a month, and you can subscribe directly via PlayStation or buy a three-month subscription with a PlayStation Plus gift card, which is
available at Amazon, Best Buy, and Target for $30.
</item 21>

<item 22>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
Some of these challenges involve working together to create a specific shape. Others require teamwork to shoot a ball into a hoop or fill up a basin with water.
Bring your most levelheaded (or, alternatively, chaotic) friends.

Another Switch take on a stone-cold classic, Nintendo’s fight-to-the-death brawler is stocked with all of your favorite characters. Play with up to seven other
people and survive to be the last one standing.

TMNT: Shredder’s Revenge is a return to the halcyon days for any TMNT fan, and a truly excellent beat-’em-up brawler. Players can choose between the four
Turtles — Leonardo, Michelangelo, Donatello, and Raphael — along with April O’Neil, Master Splinter, or Casey Jones.
</item 22>

<item 23>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
As we donned Samus’ suit and explored strange planets, aggressive alien lifeforms could now get right in our faces, forcing us to dodge, strafe, and roll (in
morph ball form, naturally) using all three dimensions. No longer would we sit back and watch as Samus dipped her toe into a pool of lava; in first-person, as
molten fire spread over our visor, we’d really feel the pressure to find that Varia Suit upgrade. And perhaps most importantly, from behind Samus’ visor, we
gained the ability to scan our enemies and environment, collecting and translating logs from the long-dead Chozo aliens who once inhabited these now-hostile
places.

The world of Prime is harsh and unrelenting. (Save points will, at times, be quite far from one another.) But it’s worth buckling down and pushing through the
pain points to discover this world’s secrets. —M. Myers

18.
</item 23>

<item 24>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Nintendo Switch lovers, meanwhile, might enjoy an annual subscription to Nintendo Switch Online , which starts at $19.99 a year (Amazon, Best Buy, and
GameStop). The membership lets giftees play with more than 70 retro games released during the NES, SNES, and original Game Boy eras. They can also play online
with friends and access cloud saves.

, which starts at $19.99 a year (Amazon, Best Buy, and GameStop). The membership lets giftees play with more than 70 retro games released during the NES, SNES,
and original Game Boy eras. They can also play online with friends and access cloud saves. If you’re willing to fork out extra money, you can also buy an annual
Nintendo Switch Online + Expansion Pack subscription . In addition to offering all the same benefits as the Switch Online membership, it also grants access to
Game Boy Advance, Sega Genesis, and Nintendo 64 games, as well as DLC content for some titles.
</item 24>

<item 25>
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
</item 25>

<item 26>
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
</item 26>

<item 27>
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
</item 27>

<item 28>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
Fighting sticks can be really pricey. Thankfully, this fighting stick for the Xbox and PC is a great yet affordable option for getting into fighting games. $75
at Woot

The top-selling stuff on Polygon this week

The best entertainment deals this week

If you’re a fan of The Legend of Vox Machina series on Prime Video, you can pick up a two-disc Limited Edition vinyl LP of the soundtrack for just $37.56 on
Amazon, its lowest price to date. The soundtrack is packaged in a full-color gatefold sleeve and even contains exclusive tracks not featured in the series.

We recommend a lot of vinyl during our weekend posts, so it seems fitting that we should point you toward a solid record player. The Victrola Revolution Go
record player is one of the more unique suggestions from our 2023 Holiday Gift Guide and is currently on sale for around $125 in a variety of striking colors.
</item 28>

<item 29>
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
</item 29>

<item 30>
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
</item 30>

<item 31>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
In the vein of Event Horizon, Sunshine, and Alien, Dead Space was a paragon for sci-fi horror in a confined and claustrophobic setting. Its remake has brought
that same vision to gorgeous new life, bringing quality-of-life changes and underappreciated updates (it has made several previously useless weapons into viable
tools in protagonist Isaac Clarke’s arsenal), making it hard to imagine ever going back to Visceral Games’ phenomenal original. —M. Mahardy

Related The Dead Space remake changes all the right things

13. Octopath Traveler 2

Developers: Square Enix, Acquire

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, and Windows PC

The first Octopath Traveler was one of those games that was as enjoyable to play as it was painful: enjoyable because so much of it kicked ass, but painful
because so much of it dragged the positive aspects down. In other words, it stood on the precipice of excellence, but couldn’t quite cross the line.
</item 31>

<item 32>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It actually might be impossible to be angry while playing this game. Hearing the little Pikmin hum as they carry a huge peach (that they call a “mock bottom”)
across the map is enough to melt anyone’s heart. In fact, I was pretty sad when the game ended. I could command these little guys and my puppy friend to collect
things forever.

All told, the game is beautiful, and, thanks to its quasi real-world setting, it makes me see my own world differently — there’s something special to be found
everywhere, even in the tiniest corners. Maybe all my little trinkets go missing because a little guy needs it to return home. He can have it.

Even if you’ve never played a Pikmin game before, this game is good, and it’s the perfect place to start. (And then you can play all the rest of them, which
have been conveniently ported to the Switch!) —JL

Related Pikmin 4 will turn you into an obsessive collector

4. Super Mario Bros.
</item 32>

<item 33>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
Each run where you die doesn’t feel like a loss — the story is simply that propulsive. There are so many weapon and buff combinations to try, you’ll be eager to
hop into your next playthrough, making the Switch’s portability crucial. Hades is for the Greek mythology nerds, but it’s also for everyone.

Stardew Valley

Solo developer and composer Eric Barone created both a game and a phenomenon with this one, which is inspired by the Harvest Moon series. In Stardew Valley you
inherit a farm from your grandfather, and move in as you’re eager to leave the corporate life behind. Farm, mine, fish, and make friends with the locals in
Pelican Town. It’s so easy to think to yourself “just one more day” and then lose hours, days, and months even to building out your farm, wooing a townsperson,
and completing community bundles. The multiplayer is also excellent, as you can share a farm with up to three other players.
</item 33>

<item 34>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
The multiplayer is also excellent, as you can share a farm with up to three other players.

Hollow Knight

You’re a lonely knight, wandering through the crumbling halls of an enormous and wending kingdom — home to a defunct civilization of bugs — with only a nail as
a weapon. But not to worry: your arsenal of attacks and powers grow the more you explore and defeat bosses. Hollow Knight is one of the best Metroidvanias (and
Souls-likes) on the Switch, owing to its precise platforming mechanics, its memorable cast of characters, and a sprawling map full of secrets. There’s no better
feeling than doing a little digging and then finding an entirely new region on the map. Hollow Knight captures that feeling — and you’ll want to take the game
with you.
</item 34>

<item 35>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The best games this year told their stories in interesting ways, be it ignoring your superpowers to bike through your old neighborhood in Queens, a musical
number, or fractured memories hidden in a puddle. But Baldur’s Gate 3 takes experimental storytelling to another level. Every choice and every new direction is
a simple success, fail, or crit away. One roll of the dice after another can take you all the way from a crashed Nautiloid to the city of Baldur’s Gate itself.

In a year filled with beautiful stories and powerful moments, it’s the spinning whir of Baldur’s Gate 3’s d20 that defined video game storytelling in 2023. —RG

1. The Legend of Zelda: Tears of the Kingdom

Developer: Nintendo EPD

Where to play: Nintendo Switch

Princess Zelda is missing. Ganondorf has returned, somehow, and he’s really hot. So an age-old hero in a green tunic has to step in.
</item 35>

<item 36>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
When we award the Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth
fitting into your schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .

It appears, at first glance, that Valve cribbed from Nintendo’s playbook with the Switch OLED, for which Nintendo upgraded the device’s screen but not its guts.
In terms of raw power, the Steam Deck OLED is identical to the original Steam Deck. Valve says this synchronicity is meant in part to continue to provide
developers with a single goal when optimizing their games — though it promises that the Steam Deck 2 (which the company hopes to release in two to three years)
will have a generational power leap.

For those who haven’t tried a Steam Deck, though, I wouldn’t wait for its sequel. Because while Valve hasn’t upped the horsepower, it has improved practically
everything else.
</item 36>

<item 37>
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
</item 41>

<item 42>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
It also adds some new ones to the mix, like volleyball and chambara (a great complement to Wii Sports’ boxing). Just make sure you have enough space around you
so you don’t accidentally hit your television.

No multiplayer Nintendo Switch list would be complete without mentioning the most recent edition of 20-year series Mario Kart. Though the game came out in 2017,
it still reigns supreme, as far as kart racing goes — and it still gets new courses, like the recent addition of Mario Kart 7’s Rainbow Road.

Scramble with your friends to operate a spaceship hurtling through outer space. Each of you can only pilot one of the ship’s eight total control panels at any
given time. We hope you like your partners, because you’ll be shouting directions and trying not to lose it as you work together.

The premise is simple: Each of you is a piece of paper, and you can cut shapes out of one another in order to accomplish tasks. Some of these challenges involve
working together to create a specific shape.
</item 42>

<item 43>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
That's a $30 discount. Both the USB-C and Lightning models are on sale; the latter is compatible with Apple's iPhone 15 series as well as numerous Android
phones. We gave the Backbone a positive review last year, and we recommend it in our guide to the best gaming handhelds: It's more cramped than a traditional
gamepad, naturally, but it has all the requisite buttons to play modern games, it's extremely easy to set up and it works well for remote streaming from your
console or PC. If nothing else, it's a much better value than the PlayStation Portal.

PlayStation, Xbox and Switch video game sales

If you're all set on the hardware front, a truckload of PlayStation 5, Xbox Series X/S and Nintendo Switch games have dropped in price for Black Friday too.
Both Sony and Microsoft have rolled out holiday sales on their respective digital storefronts, while a number of physical games are down to new lows at Amazon,
Best Buy and others.
</item 43>

<item 44>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Super Mario Bros. Wonder

Developer: Nintendo EPD

Where to play: Nintendo Switch

When you activate Super Mario. Bros. Wonder’s delightful whimsy — via the aptly named Wonder Flower — the game becomes more than a 2D platformer. Super Mario
Bros. Wonder is a musical, a quiz show, a race, or a hidden object game. Pipes become inchworms, Piranha Plants burst into song, and Yoshi becomes a goddamn
dragon. Wonder is the first side-scrolling 2D platformer in the Super Mario Bros. line since New Super Mario Bros. U in 2012, and it’s both a faithful rendition
of the classic format and a complete reinvention of the series’ irresistible formula.

Each and every level in Super Mario Bros. Wonder finds some new way to delight and surprise. It’s constantly introducing new ideas, enemies, and wrinkles, only
to pull back on them just when it’s on the verge of becoming rote.
</item 44>

<item 45>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
(Especially as Diablo 4 hasn’t made its way to Nintendo Switch.)

This one is not for the faint of heart. Work with a friend to excavate cave levels, avoid the dangers within, and ration supplies. In local co-op, if one of you
dies, you can bring them back to life by finding a coffin. Ragdoll physics — not to mention turkey riding — add challenge and humor to one of the best
platformer roguelikes.

This edition of Rayman Legends has all of the platforming and hijinks that the series is known for. Play through delightful levels and time trials, and collect
to your heart’s content. Having multiple players is particularly helpful for respawning, as the game ramps up in difficulty in its later levels.

Sure, racing games and soccer games are fun on their own — but mashing the two together results in something bizarre and unforgettable. Rocket League asks what
other games don’t dare to: What if you played soccer? And what if you did that with rocket-powered vehicles?
</item 45>

<item 46>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Fortunately, the internet is filled with travel-oriented gifts, ranging from the obvious — like airline gift cards — to national park passes.

A GetYourGuide gift card provides an easy way to take advantage of guided tours and fun tourist attractions at various destinations around the world, allowing
your loved one to explore volcanoes like Italy’s Mount Etna or swim with sharks in Cape Verde.

provides an easy way to take advantage of guided tours and fun tourist attractions at various destinations around the world, allowing your loved one to explore
volcanoes like Italy’s Mount Etna or swim with sharks in Cape Verde. A Pack & Go gift card (Amazon and Target) covers almost everything your giftee will need
while on vacation. They can use it on a Southwest Airlines flight, buy gas from Chevron or Texaco if they’re on a road trip, and even book an Airbnb or place a
Grubhub order.

(Amazon and Target) covers almost everything your giftee will need while on vacation.
</item 46>

<item 47>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
Many games are huge. Others are endless. Some are so exciting that they swallow our news feeds whole. That’s where Polygon’s What to Play comes in: We curate
the best, most innovative, and most intriguing games on every platform, so you can spend less time searching, and more time playing.

eCongrats, you are the owner of a Nintendo Switch! It’s a wonderful position to be in, as the console has a robust, delightful library of games. Plus you not
only get to play them on a television screen or monitor; you can also take the console with you wherever you need to go. And it doesn’t hurt that there are tons
of cute Joy-Con colors, a great pro controller, and lots of themed peripherals for fans of all stripes.

The hardest part is where to even start, in terms of sorting through your options. Luckily, we’ve got six recommendations, ranging from modern Nintendo classics
(that you can’t play on any non-Nintendo console) to indie games that are perfect for the Switch.
</item 47>

<item 48>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
You play as Peppino Spaghetti, a chef who must race up the pizza tower in order to defeat the existential threat posed by Pizzaface, an enormous floating pizza
that also happens to be sentient. Super normal stuff. To get there, you platform through a series of levels, picking up speed as you zoom through enemies and
obstacles. It’s easy to get into a flow state.

Pizza Tower also beautifully captures the essence of the Wario Land series. The game is delightful to look at, with an irreverent art style that’s referential
to late-’90s and early-2000s cartoons, and absurd enemies and animations. Levels are also chock-full of secret rooms, passageways, and treasures, making it hard
to put down and fun to replay. —N. Clark

Related Pizza Tower is platformer paradise for Wario freaks

37.
</item 48>

<item 49>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
Galactic travel! 2D Mario, conversely, defaulted to a vessel for nostalgia.

I can say with confidence that Wonder shares those early games’ inventiveness, and their disregard for what should and shouldn’t be in a Mario game. When
playing Wonder, I’ve imagined how it came to be: In my fantasy, since the ’90s, every time a Nintendo developer had an idea that “didn’t fit the tone” or
“wasn’t Mario enough,” they wrote it into a notebook. And eventually, with no space left, someone had the gall to say, “Let’s turn this stuffed notebook of
chaos into a game. Because why shouldn’t Mario be an elephant? Why shouldn’t Wigglers wear roller skates? And why shouldn’t Luigi skydive?”

Wonder’s creators have so many new ideas to share that their creativity is unapologetically wasteful, which I say as a compliment. Many gimmicks in Super Mario
Bros.
</item 49>

<item 50>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 50>

<item 51>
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
</item 51>

<item 52>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
Time passes as it does in real life, so the game paces itself perfectly for daily engagement with tasks to accomplish — and fees to pay Tom Nook, the raccoon
that lends you all of your supplies and lodging.

Even more fun, you can visit other friends’ islands. So if you’ve got friends who also have the game on Switch, they can give you a tour, and lend you a hand in
the form of gifting bells or other items.

Super Mario Odyssey

In a sea of truly excellent Mario games, Super Mario Odyssey stands out as the choice for the Switch. This game was released specifically with this console in
mind, and it perfectly mixes classic, whimsical Mario platforming with the expansiveness of a large world. You get to run around tons of different maps — this
notably includes my favorite metropolitan area in any Switch game, New Donk City — some of which reference past installments of the franchise.
</item 52>

<item 53>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
I’ve donated hours and hours of my life to this deceptively simple roguelike bullet-hell — min-maxing various buffs in order to avoid waves of mob attacks. But
multiplayer changes everything. Having more reinforcements to fight waves of attacks means each player can try out unique combinations of weapons and buffs.
Just make sure you and your teammates stay in the same screen; there isn’t split screen.

Though packing up and moving is a pain in the neck in real life, Moving Out 2 turns the experience into a goofy, whimsical group experience. Play as a member of
the F.A.R.T. moving crew (yes, you read that correctly) attempting to move furniture, and other items, around some highly inconvenient spaces.

Now more than a decade old, Diablo 3 is still a great local multiplayer choice, especially on the Switch. The action RPG, which felt bombastic when it first
came out, has become a very comforting grind game that I get to share with friends.
</item 53>

<item 54>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Fading Afternoon ends when Seiji’s time runs out. Based on the choices you make, the consequences of which are initially obfuscated, this could be five minutes
after the game begins, or it could be five hours. He has a bad cough and a pack of cigarettes, each a metaphor for the ticking clock inside of him. You could go
to work, brawling on the streets. Or you can simply pass the time: Listen to a jazz band. Play video poker. Buy a home. Fall in love. You have the time, until
you don’t. —Joshua Rivera

43. Suika Game

Developer: Aladdin X

Where to play: Nintendo Switch

I thank VTubers every day for many things, but I will kiss the feet of the anime avatars that introduced me to Suika Game. The engrossing
2048-meets-Tetris-with-physics fruit drop game has become my go-to whenever I need to kill some time.
</item 54>

<item 55>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
The best deals of the year were once known to occur during Black Friday and Cyber Monday, which in 2023 take place on Friday, Nov. 24, and Monday, Nov. 27,
respectively. Not anymore!

In 2023, the best Black Friday deals kicked off on Nov. 17 at Amazon, Best Buy, Walmart, and other retailers. Instead of hosting all of the doorbuster deals on
one day right after Thanksgiving, retailers see the value in maximizing the amount of time you have to shop for products before Black Friday. And I’ve gotta
say, it’s quite nice to not feel rushed while shopping.

In addition to presenting you with the best board game deals and price drops on gaming monitors, plus deals on SSDs and microSD cards, there are some bits of
info and wisdom I’ve organized into sections below that might help you feel more informed as you begin to shop for the holidays.
</item 55>

<item 56>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $39.88+ Walmart Target GameStop

Magna-Tiles Jungle Animals (25-piece set) It’s a proven fact that everything is more fun with magnets. Don’t believe us? Just ask any four-year-old child.
Magna-Tiles’ jungle-themed set unites two things most kids love: animals and magnets. How do they work? Who knows? Nor do we think anyone is going to care when
there’s a caiman and magnetic sloth this adorable involved.

Price: $39.99 Amazon Walmart Macy’s

Pokémon Matching Family Pajamas The family that Thunder Shocks together stays together. If your little ones are engrossed in the Pokémon world, then a fun way
to engage with their hobby is with a little dress-up. Who needs cheesy red flannel and holiday PJs when you can wear the many expressions of Pikachu? It’ll make
for much cuter family photos, I assure you.
</item 56>

<item 57>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Follow us!

Gifts for the bookworms

Obviously, you could just gift a bibliophile a book and they’d probably be happy. But what if you don’t know what your giftee is into or simply want to give
them more options? In that case, a gift card to their favorite bookstore or a subscription to something like Kindle Unlimited, which grants members access to
millions of ebooks and even select audiobooks, is a good idea. That said, we’ve rounded up some of our favorite alternatives below.

For fans of Marvel and DC comics, as well as manga like Fairy Tale, a Comixology Unlimited subscription is perfect. For $5.99 a month, they’ll be able to enjoy
over 45,000 comics and graphic novels, not to mention more than 2,400 manga titles from their phone or tablet. Subscribers also get discounts on select digital
books.

is perfect.
</item 57>

<item 58>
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
</item 58>

<item 59>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
Hi-Fi Rush is a witty and wild game that features an excellent original soundtrack in addition to licensed songs from Nine Inch Nails, The Flaming Lips, and The
Prodigy (just to name a few).

We’ve said it before, but once again, I’m kindly asking that nobody pay more than $350 for an Xbox Series X during the holidays. If you missed out on the chance
to pick up the Diablo 4 Xbox Series X bundle for $349.99, Walmart and Amazon are currently offering the Xbox Series X as a standalone purchase for the same
price, which is still a $150 discount off the standard price of the Microsoft console.

Related The best accessories for your Xbox Series X

It’s a bit of a bummer that this Xbox Series X deal lacks a pre-packaged game, but there are still plenty of sales floating around to add some excellent titles
to your Xbox library without paying full price.
</item 59>

<item 60>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I went into Tears of the Kingdom thinking I wouldn’t build much — I’d just follow the story and get through it; I left feeling like a genius engineer, building
all manner of bizarre contraptions (but mostly long bridges) to sail through skies and trundle over mountaintops.

I still catch my breath remembering that first time diving deep into the darkness of the Depths — the amazement I felt upon discovering a whole other world
underneath the one I knew, filled with skeleton horses and gloom-splattered Bokoblins.

And I remember when I realized where Princess Zelda really was… and then, many hours later, learning where she really was.

I never wanted to stop playing Tears of the Kingdom. I did stop, eventually — the year of 2023 in video games has spoiled us all with hearty meals and sweet
desserts — but I never stopped thinking about it. Every now and then, I picked my Switch back up to seek out another Lightroot, or solve another shrine’s
puzzle, until there were none left.
</item 60>

<item 61>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
So an age-old hero in a green tunic has to step in. We all know the beats — how could you possibly make that into anything new?

Tears of the Kingdom definitely didn’t seem like it was poised to make that happen: a sequel to one of the most popular Zelda games ever made, originally
conceived as DLC, and built on the same map. Yet, it is something else entirely. It’s not just that Breath of the Wild was a rough draft for Tears of the
Kingdom — it’s that the entire Zelda series was a collection of stepping stones that led in winding, influential pathways to this wacky, wonderful, and
thoroughly new world of Hyrule.

I mean, Ultrahand alone. Just absolutely slathering pieces of wood in what amounts to magical Gorilla Glue and watching in wonder as the game’s physics engine
roars to life in response.
</item 61>

<item 62>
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
</item 62>

<item 63>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—M. Myers

18. Shadow Gambit: The Cursed Crew

Developer: Mimimi Games

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Shadow Gambit: The Cursed Crew may very well be the most bittersweet entry on this list. It is, for my money, one of the best games to be released in 2023. It
is also the swan song of Mimimi Games, one of the most underappreciated studios making games throughout the last decade. Mimimi announced its planned closure
only two weeks after releasing its final game. This makes The Cursed Crew its swan song. It is also the team’s magnum opus.
</item 63>

<item 64>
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
</item 64>

<item 65>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
Sure, couch co-op can also mean getting revived just to get ragdolled across spikes in Spelunky 2. But it sure beats dying alone.

And if you’re looking for more platform-agnostic couch co-op recommendations, here are our favorite local multiplayer games, games to play with a Valentine’s
Day beau, and a Dear Polygon column about couch co-op. Our last update added Escape Academy.

For two players

This modern-classic farming sim game takes its cues from the Harvest Moon series, and running a farm with your friends only adds to the fun. You can work
together to plant and harvest crops or spend your days doing different activities, like fishing or mining. Local co-op is available for two players — just don’t
forget to build an extra cabin on your farm. (Up to four can play with online multiplayer.)

This Switch remaster includes both Portal and Portal 2, seminal games well worth the revisit.
</item 65>

<item 66>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
When we award the Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth
fitting into your schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .

But, if you’re curious about the “Wonder” — if you’re not too precious about video game tradition — you can find within each Wonder stage a Wonder Seed, a
Mario-sized ball of botany that morphs the environment into something indeed quite wonderful. Like a musical number.

To choose wonder is to flood the atmosphere with lava-lamp plasma, send gravity into convulsions, or transform your hero into any variety of creatures — or even
inanimate objects. As my stoned college roommate once postulated while ripping an apple bong: “You always see the scenery, but have you ever wanted to be the
scenery?” Reader, he dreamt so we could live. For a moment, Mario gets to be the background.

The brilliance of Super Mario Bros.
</item 66>

<item 67>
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
</item 67>

<item 68>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Amazon’s fall Prime Day event is underway. For more deals we recommend across all categories, check out our full roundup here.

Amazon Prime Day is one of the best times of the year to save on a wide variety of video games. Titles released in the last few months are getting some decent
discounts (which still beats paying full price), and many older games from the last few years fall to their best bargain-bin prices (which is great for stocking
up on those “Man, I’ve been meaning to get around to that one” games).

Related The best October Prime Day deals available on Day 2

Here, we’ll go over all the best gaming deals we can scrounge up during Prime Big Deal Days across PlayStation 5, PS4, Xbox Series X / S, Nintendo Switch, and
PC. We’re also on the lookout for hardware deals on things like controllers, streaming peripherals, and the consoles themselves.
</item 68>

<item 69>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
There’s no better controller for the PS5 than this one. It’s a good controller for using PS Remote Play, too. When it’s connected to an Android device for a PS
Remote Play session, the DualSense supports adaptive triggers in games that take advantage of the feature.

8BitDo’s $19.99 USB Adapter 2 also works perfectly with the DualSense, letting you play games on your Switch with it once it’s paired. I preferred to play
Splatoon 3 with my PS5 controller’s analog stick arrangement. Heck, it even supports gyroscopic camera movement, just like the official Switch controllers.

Just like Microsoft, Sony also has its own pro-grade controller. It’s the $199.99 DualSense Edge, which is compatible with the PS5. It’s tempting to call out
its similarities to the Xbox Elite Series 2, of which there are plenty, but it’s more helpful to speak about how it differs. For one, its stick modules can be
replaced entirely — a move that makes the DualSense Edge a little more user-repairable.
</item 69>

<item 70>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
We’re coming up for air from our coverage of The Game Awards to loop our readers in on some of the best deals happening this weekend. If you’re looking to
experience some of the winners from the 2023 Game Awards for yourself, you can find discounts on a variety of titles on Steam. Some other highlights you might
want to check out include a sitewide sale on Blu-Rays from The Criterion Collection, and the Xbox Series X matching its Black Friday price on Walmart and
Amazon.

As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the
best-selling products that have made a recent appearance on our site.

The best gaming deals this week

Steam is discounting many contenders from the 2023 Game Awards and winners from the past nine years.
</item 70>

<item 71>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
There’s also lots of power-ups and critters to turn into, courtesy of partner character Cappy — you get to play as a T-Rex in a segment of the game — and hidden
collectibles for the exploration inclined. Collect Power Moons and save the day. The world is your oyster.

Acclaimed indie games perfect for the Switch’s portability

With so many celebrated indie games, it can be hard to know which platform is the best to play them on. Here are three of our absolute favorites for the Switch.

Hades

In Hades, you play as Zagreus, prince of the underworld, fighting your way out of hell and onto the surface in this truly excellent roguelite. It’s got a
fantastic, full cast of gods who give you various powers you can mix and match during the course of each run. But these deities are just one of many lovable,
complicated, and extremely hot characters you meet along the way, as Zagreus’ story unfolds.
</item 71>

<item 72>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
Many games are huge. Others are endless. Some are so exciting that they swallow our news feeds whole. That’s where Polygon’s What to Play comes in: We curate
the best, most innovative, and most intriguing games on every platform, so you can spend less time searching, and more time playing.

There’s a lot to love about the Nintendo Switch, not least of which is the abundance of titles with local multiplayer features, making it a great console for
game night with friends or a casual play session with a roommate. We’ve collected some of our favorite titles that allow for good old-fashioned local play.

It’s also my preferred play style, as the last few years have given me more excuses to stay in and try new games. Local multiplayer makes ass-kicking games much
more approachable, thanks to friends respawning my character. I also love building something together in real time, like a farm in Stardew Valley, or causing
communal chaos like with Untitled Goose Game’s treacherous honking.
</item 72>

<item 73>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
For a moment, Mario gets to be the background.

The brilliance of Super Mario Bros. Wonder is that the choice is one of “and,” not of “or.” The traditional and the topsy-turvy coexist. Across six worlds, the
creators of Wonder offer a menu of familiar stages that, should you like, can be prepared with extra spice — or paired with the family-friendly equivalent of
ayahuasca. That particular drug comparison isn’t flippant: At one point Toad licks the ol’ Wonder Seed, and suddenly he’s riding a dragon.

Wonder Seeds can add a splash of difficulty, but help is perpetually available in a fashion that’s considerate rather than patronizing. Gone are time limits.
Extra lives can be purchased at a low cost with the game’s abundant purple currency.
</item 73>

<item 74>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Metroid Dread $ 40 $ 60 33 % off $ 40 $ 40 $ 60 33 % off Metroid Dread is the fifth mainline entry in Nintendo’s storied franchise. The 2D side-scroller is a
direct sequel to Metroid Fusion, a Game Boy Advance title from 2002. Read our review. $40 at Amazon (digital)

Cuphead (Nintendo Switch) $ 28 $ 40 30 % off $ 28 $ 28 $ 40 30 % off Inspired by the animated cartoons of the 1930s, Cuphead is a platformer and bullet-hell
game with a stylish nod to old cartoons. It’s also an unforgiving platformer with a high skill ceiling and little room for error. The Nintendo Switch cartridge
version includes the Delicious Last Course DLC expansion, adding Ms. Chalice as a playable character.
</item 74>

<item 75>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$400 at Amazon (refurbished)

Jsaux Mod Case for Steam Deck $ 24 $ 30 20 % off $ 24 $ 24 $ 30 20 % off A protective modular case system for Valve’s Steam Deck. It consists of a base case
with grippy texture, a built-in kickstand, a removable lid, and a rear mounting system that can attach a power bank using an adjustable strap or Jsaux’s add-on
cooling fan. $24 at Amazon

Jsaux’s 45W USB-C charger with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a
Nintendo Switch or just about any USB-C phone or tablet. It’s just $15.19 ($3 off) right now at Amazon.

with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a Nintendo Switch or just about
any USB-C phone or tablet.
</item 75>

<item 76>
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
</item 76>

<item 77>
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
</item 77>

<item 78>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
The reward isn’t XP or limited-edition outfits. It’s the play itself.

Don’t mistake the creative abundance (and refusal to wear out one’s welcome) for a short game. Levels are everywhere. Wonder’s map features six worlds, but
levels can also be found in the hub area, along with... to avoid spoilers, let’s just say elsewhere. The familiar rhythms of a Mario game have been broken, with
bosses appearing without warning, some worlds ending with no boss fight at all, and the occasional surprise stage that materializes like a mirage.

Whether or not Super Mario Bros. Wonder is the unofficial Super Mario Bros. 5 that dorks like me have long wanted, I’ll leave to the forums. But I will say
this: What a joy it is to play a Mario game and not already know how to read it, to not have my muscle memory do more work than my brain.

With rumors that the Nintendo Switch’s successor could arrive early next year, I would be fine if Wonder were this console’s last big release.
</item 78>

<item 79>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
There are frankly too many deals for us to list them all here, but some highlights for PlayStation and Xbox owners include Assassin's Creed Mirage and the
dramatic action-RPG Final Fantasy XVI for $40 each, God of War Ragnarök for $35, Gran Turismo 7 for $30, the rhythm action game Hi-Fi Rush for $22, Marvel's
Spider-Man: Miles Morales and Horizon Forbidden West for $20 each and Halo: The Master Chief Collection for $10. Many of those make our lists of the best PS5
games and best Xbox games.

On the Switch side, the turn-based strategy game Mario + Rabbids Sparks of Hope is on sale for $15, Xenoblade Chronicles 3 and Luigi's Mansion 3 are each down
to $40 and the excellent 2D platformer Donkey Kong Country: Tropical Freeze is down to a new low of $30. There are plenty more games on sale beyond those, and
we expect to see more PC game deals over the course of the week.
</item 79>

<item 80>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is currently available via gift card at Amazon and
Walmart for $71.89 ($8 off).

. In addition to offering all the same benefits as the Switch Online membership, it also grants access to Game Boy Advance, Sega Genesis, and Nintendo 64 games,
as well as DLC content for some titles. Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is
currently available via gift card at Amazon and Walmart for $71.89 ($8 off). Alternatively, you could buy a gift card to a store like GameStop (Amazon,
GameStop), which is useful if you don’t know which console your giftee prefers or want to give them the option of buying accessories and games.

Gifts for the adventurers and globe-trotters

Is your giftee in dire need of a screen break?
</item 80>

<item 81>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
And what if you did that with rocket-powered vehicles?

Towerfall Ascension is the gold standard for 2D arena games. Players are archers and must fight each other with well-placed arrows, or by stomping from above.
Movement is a dream with dodging and dashing in the air, lending each character a spry and agile feel. Different multiplayer variants, like starting with just
one arrow and having to scavenge for others, keep rounds feeling fresh.

This bestseller is a no-brainer for anyone looking to spend time with friends in a sandbox world. Mine, build, dig, fish, plant crops, and protect yourself from
the monsters that come out at night — and most of all, survive.

This definitive remaster bundles Overcooked and Overcooked 2 (both excellent games) into one delicious package. Prepare orders for hungry customers while facing
ridiculous odds — like cooking in a hot air balloon with cooktops that sometimes catch on fire, or while crossing a busy street.
</item 81>

<item 82>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Subscribers also get discounts on select digital books.

is perfect. For $5.99 a month, they’ll be able to enjoy over 45,000 comics and graphic novels, not to mention more than 2,400 manga titles from their phone or
tablet. Subscribers also get discounts on select digital books. You can also gift a Book of the Month membership , which currently starts at $59.99 for a
three-book plan. The company curates a small selection of five to seven bestsellers and classics for members every month, making it easy to quickly choose
something to read.

, which currently starts at $59.99 for a three-book plan. The company curates a small selection of five to seven bestsellers and classics for members every
month, making it easy to quickly choose something to read. If your giftee prefers to pick up books from brick-and-mortar bookstores, a gift card to Barnes &
Noble (Barnes & Noble, Amazon, or Best Buy) might be a good idea.
</item 82>

<item 83>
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
</item 83>

<item 84>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $8.95+ Amazon Mark-My-Time

Echo Dot Kids (fifth-gen) The animal-themed kids version of Amazon’s latest Echo Dot boasts all the same features as the regular model but comes equipped with a
selection of age-appropriate games. The Alexa speaker also comes with a one-year subscription to Amazon Kids Plus (which houses a large assortment of
audiobooks) and a two-year accident protection plan.

Price: $27.99 Amazon Best Buy Target

Shadows in the Forest Shadows in the Forest is a cute tabletop game you can play in the dark, a la flashlight tag. Anywhere from two to seven players can join
in on this asymmetrical game, which is easy enough to play for the whole family. One player uses the lantern to search for the other players’ Shadowling
characters, encouraging the group to work together.

Price: $31.99 Amazon Legacy Toys

A Very Spidey Christmas Remember that brief gag from Spider-Man: Into the Spider-Verse about Spider-Man having a Christmas album? No?
</item 84>

<item 85>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
Again, you can do that by clicking the “Add a Game” option on the bottom left corner in the Steam client.

“This is a very solid, unassuming but beautifully engineered pad, with Nintendo’s typically great ergonomics and switchgear. The D-pad is one of the best out
there, and those lovely, fat, responsive face buttons will give you SNES flashbacks in a good way” —Oli Welsh

Alternatively, if you don’t want to use Steam to play your games, relying on DS4Windows and its bevy of drivers is a free yet slightly advanced way to make
Windows recognize your Switch Pro wireless controller. Of course, that $19.99 8BitDo USB Adapter 2 that I keep referencing can come in handy here, too. After
plugging it into your PC and tethering wirelessly to it, you’re good to go — no fussing with apps required.

The Switch Pro controller is, unsurprisingly, a fantastic Switch controller.
</item 85>

<item 86>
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
</item 86>

<item 87>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
While both of them are masterful accomplishments — putting Link in an open world, and reimagining the scope of what is possible in exploration and puzzling —
we’ve gone with Breath of the Wild as the starting point, because it’s where this iteration of Link’s story kicks off (and because it’s extremely accessible to
newcomers). It has all of the joy of exploration on a vast map, as Link can climb and glide all over, without mechanics introduced in the sequel that can be
overwhelming (as well as expansive).

Animal Crossing: New Horizons

Animal Crossing games have long been loved for their chill farming sim vibes and adorable villagers, but Animal Crossing: New Horizons perfected the genre.
Great for newcomers to consoles and veterans of the genre alike, the game sticks you on an island where you get to design a cute house, harvest materials, catch
bugs and fish, and court animal villagers.
</item 87>

<item 88>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
This year, we have the Avengers of rhythm games, Theatrhythm Final Bar Line, and Paranormasight: The Seven Mysteries of Honjo, an excellent riff on the visual
novel penned by a beloved storyteller — whose best series has never appeared in the U.S.

What should you know about Paranormasight before you play? Well, ideally nothing. Why else would I be eating up my word count?

But if you insist: It’s a mystery — and a horror mystery at that. You travel to 1980s Japan, specifically the Tokyo neighborhood of Honjo, located not so far
from the modern Tokyo Skytree. It’s hard to imagine that modern landmark ever towering alongside these streets, which are filled with shadows and lethal curses.

If you have even a passing interest in urban legends, spooky folklore, cults, and deadly rituals, or you’ve enjoyed series like Zero Escape and Danganronpa,
Paranormasight is an easy recommendation.
</item 88>

<item 89>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
If you’re searching for that classic Super Mario feeling in a modern 3D world, look no further. (Or if you’ve always wanted to play as Mario in a cat suit.)
Play as Mario, Luigi, Peach, or Toad — each of them has a slightly different perk. Luigi can get a bit more air in his jump, while Toad is a bit faster.

The Mario Party series reigns supreme as a family-friendly, chill party time. In this board game-style title, players pick their favorite Nintendo character and
then roll the dice to land on a spot on the board. Players compete in minigames, including a baseball-bat-swinging rhythm game, rowboat race, snow catching, and
so many more.

Wii Sports’ legacy will never be forgotten (nor will its banging soundtrack). Nintendo Switch Sports gracefully takes up the mantle of its predecessor, along
with many of the same classic sports, like bowling, golf, and tennis.
</item 89>

<item 90>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Gifts for film and TV buffs

Regardless of whether you’re shopping for a movie buff or an avid sports fan, there are a number of subscriptions on the market that’ll grant your giftee access
to a wide range of content. Below are some of the most popular, as well as a few catered toward anime diehards, horror lovers, and those looking for something
more niche.

The Disney Bundle (monthly subscription, with ads) $ 15 The Disney Bundle caters to all kinds of passions as it grants ad-supported access to Disney Plus, Hulu,
and ESPN Plus for $14.99 a month. That way, sports fans can watch all the latest games, while the rest of the family streams Percy Jackson and the Olympians,
Ahsoka, and The Bear. $15 at Disney

Gifts for the gamers

If you’re not sure which type of games your giftee prefers, you can gift them an Xbox, PlayStation, or Nintendo subscription.
</item 90>

<item 91>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
To survive after the Wii U, Nintendo had to bring together its console and handheld designers and create something unlike anything on the market, without
sacrificing what had gotten the company to that point. As the sun sets on the Switch, after an unprecedented run of success, along with arguably the best
entries in many of the company’s biggest franchises, we get Super Mario Bros. Wonder.

Like the Switch itself, Wonder is a collision between the traditional and the new. A game that’s the same as it ever was and nothing like Mario has ever been.

Super Mario Bros. Wonder will be released Oct. 20 on Nintendo Switch. The game was reviewed on Nintendo Switch using a pre-release download code provided by
Nintendo. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 91>

<item 92>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
In Luigi’s Mansion 3, you can play local co-op with player two as Gooigi (a spooky goo Luigi) after finishing the intro walkthrough and getting E. Gadd’s
briefcase. Platform your way through the haunted hotel to save your friends Mario, Peach, and numerous Toads.

This modern-day, punishingly difficult platformer has the beautiful look of vintage animation. The art direction and soundtrack are wholly unique, making the
game a joyride from start to finish, despite the challenge. Mugman, Cuphead’s sibling, can join on a local co-op journey.

Play as a Yarny (a living ball of yarn that looks like a small sprite) and solve puzzles with a friend by using your spare yarn to pull, yank, and swing. It
requires quite a bit of teamwork. Where other local co-op games might allow players to wander and do their own thing, this game is all about solving puzzles
using each other’s momentum.

Kirby games tend to be perfectly chill and incredibly adorable, and this one is no exception.
</item 92>

<item 93>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I also do not know how Recreate made me completely OK with picking up these cute animals and flinging them into black holes, poison clouds, or freezing tundras.
The second the match starts in Party Animals, all those cute fluffy corgis, rabbits, kitties, and ducks become my enemies. I will beat them with a bat until
they can’t wake up anymore, and I won’t think twice about it. Party Animals may have made me a monster? I don’t know.

The Gang Beasts-esque wiggly physics mixed with the cute characters makes for a perfect party game of fluffy fighting. —Julia Lee

Related September games you might have missed

45.
</item 93>

<item 94>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$59 at Amazon

Storage for consoles and PCs

A massive 1TB SanDisk Extreme microSD card is now $89.99 $79.99 ($13 off) at Amazon. That can store a whole lot of games on a Steam Deck or Nintendo Switch.

Samsung Evo Select microSD card (512GB) $ 30 $ 40 25 % off $ 30 $ 30 $ 40 25 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $30 at Amazon

Western Digital WD_Black SN850X SSD $ 70 $ 180 61 % off $ 70 $ 70 $ 180 61 % off The WD_Black SN850X is one of the fastest M.2 drives around, with a sequential
read speed of up to 7,300 MB/s and a write speed of up to 6,600 MB/s.
</item 94>

<item 95>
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
</item 95>

<item 96>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
No? Well, it doesn’t matter. The important part is you can actually buy a five-song EP on vinyl of Spidey’s real-life holiday album, one that features songs
from Shameik Moore, Chris Pine, and Jake Johnson. Yes, there’s even that Xmas classic, “Spidey-Bells.”

Price: $19.99+ Merchbar Discogs Marketplace

Pokémon Carry Case Playset Backpacks for children are universally cute, sure, but each and every one of them would be infinitely cooler if they opened into a
pokémon playset. This plastic backpack does just that, unfolding to reveal a collapsible climbing wall, a sparring platform, and other arid environments for
small two-inch plastic pokémon to play or battle in.

Price: $33.99+ Walmart Target Macy’s

Hurry Up Chicken Butt The best children’s games are the ones that get them learning or doing something positive without even realizing it.
</item 96>

<item 97>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $10+ Amazon We’re Not Really Strangers Toys R Us

Kit Adam mechanical keyboard Building a mechanical keyboard is a hobby oft-enjoyed by nerdy adults, but what if you could build one with Legos? The Kit Adam by
KBDcraft is just that: a hot-swappable 60 percent board with a case constructed of Lego-style bricks. Not only does that make it simple and fun to build
together but it also makes it infinitely customizable with your pieces.

Price: $99.99 KBDcraft

BuddyPhones Cosmos Plus Headphones built for kids are low key some of the best gadgets parents can own. They come in handy while doing homework and can go a
long way in keeping things a little less hectic during screen time, especially in the car. The noise-canceling BuddyPhones Cosmos Plus feature both wireless and
wired connectivity, an included case, shareable audio, and — most importantly — a volume limiter to protect young ears.

Price: $79.90+ Amazon Walmart BuddyPhones

The Super Mario Bros.
</item 97>

<item 98>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Plugs like these are a simple way to add some smart capabilities to any home, letting you turn on lights with just your voice, set automated schedules and
routines that are triggered by other activities. These would make a great stocking stuffer for anyone you know who's curious about smart home connectivity but
hasn't yet taken the plunge.

Xbox gift card

You can pick up a $50 Xbox gift card for $45 right now at Amazon and Target, a digital item that would make a good gift for a gamer who’s otherwise hard to shop
for. This card can be used on a number of things, including game downloads, in-game purchases, membership costs like Xbox Game Pass and more. If you or a loved
one is loyal to a different console, there are other digital gift cards on sale, too. A $70 PlayStation Plus gift card is going for $63 right now, while a
12-month Nintendo Switch Family plan is slightly discounted from $35 to $32.
</item 98>

<item 99>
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
</item 99>

<item 100>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
There are so many puzzles in this game — there’s even a puzzle metagame, spread across the game’s gorgeous map — and they’re each excellent, teaching you new
concepts before refracting them and forcing you to think differently. —Nicole Clark

Related November games you might have missed

44. Fading Afternoon

Developer: yeo

Where to play: Windows PC

Video games demand an account for your time. Some video games track the minutes and hours you’ve spent on screen. Others impose strict limits on how long you
play, or how much you can do. But all video games constantly ask: How will you spend your time? Seiji Maruyama doesn’t know how much time he has left. Fresh out
of prison, he’s not a young man anymore, but he doesn’t want the streets to know. So he returns to his life as a yakuza heavy, hoping to make his mark again.

Fading Afternoon ends when Seiji’s time runs out.
</item 100>
=== END ITEM id=ab177f2989d42ace ===
