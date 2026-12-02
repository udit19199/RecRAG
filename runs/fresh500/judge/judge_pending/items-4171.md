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

This file has 2 items.

=== ITEM id=702925c9849af21a ===
Gold sentences and facts:
Sentence 0: And with Wonder Flowers giving Nintendo the freedom to mix and match mechanics and enemies, there’s just so much to see.
  Fact 0.0: Wonder Flowers gives Nintendo the freedom to mix and match mechanics and enemies
  Fact 0.1: There is a great deal to see because of this freedom
Sentence 1: The enemy studies it and develops its own challenges against it, and the decision makers recognized the fact that the State of Israel is not hermetically protected.
  Fact 1.0: The enemy studies it
  Fact 1.1: The enemy develops its own challenges against it
  Fact 1.2: The decision makers recognized that the State of Israel is not hermetically protected

Retrieved items:
<item 1>
Polygon recommends six Switch games for new owners: **Breath of the Wild**, an accessible open-world Zelda built around exploration; **Animal Crossing: New
Horizons**, a real-time island-life and design game with visiting friends; and **Super Mario Odyssey**, expansive, whimsical platforming with Cappy
transformations and collectibles. For portable indie play, try **Hades**, a story-rich roguelite with mix-and-match powers; **Stardew Valley**, farming,
friendships, and co-op
</item 1>

<item 2>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
You’ll never be bored, even if you want a change from standard platform jumping.

I also have to say that this might be the best Mario and friends have ever looked, and that includes recent 3D titles like Odyssey. There is just so much detail
packed into every level and character. From the determined face Mario makes when he runs around, to the little flames that sprout from your feet every time you
jump.

Wonder’s map is also surprisingly engaging. In the beginning, I wasn’t sure if the ability to freely roam around added all that much. But as I progressed, I
found a number of secret nooks and crannies that wouldn’t have fit if the game was locked to a handful of paths. And with Wonder Flowers giving Nintendo the
freedom to mix and match mechanics and enemies, there’s just so much to see.

Don't let Wiggler beat you. Screenshot by Sam Rutherford/Engadget

Nintendo even managed to address a gripe I had about the pacing of previous 2D Marios.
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
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
Extra lives can be purchased at a low cost with the game’s abundant purple currency. A new badge system allows players to select from a growing collection of
special abilities that range from helpful (a high, floating leap) to playful (a Piranha Plant grappling hook) to silly (a triple jump tied to a musical rhythm).

Prince charming Badges are worn by a little royal bug named Prince Florian who joins you on your journey and provides the majority of conversation on this road
trip, alongside very talkative flowers sprouting across every corner of the Flower Kingdom, eager to provide a tip for a metatextual wink.

Each unlockable upgrade or special move is assigned to a badge that can be found or purchased. One collected badge can be selected before each stage, so I found
myself rotating abilities based on need. For example, when later stages added a bunch of instant-death bottomless pits, I opted for the Safety Bounce badge:
When I plunge into an abyss, the darkness spits me up like a piece of hamburger caught in its throat.
</item 4>

<item 5>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Technology greatly influences our way of thinking and is seen as the answer to everything - only no one ever asks themselves what the vulnerabilities are, and
what is the backup plan for the doomsday scenario when the technology layer collapses."

Barnea compares Israel’s sense of technological superiority with US activity during the Vietnam War between 1965 and 1968. "The Americans relied on massive
aerial bombardment with precision bombs and napalm bombs that burned huge areas, and advocated the "scorched earth" concept. They convinced themselves that the
Vietcong could not withstand it. In practice, the North Vietnamese army studied the American activity. It dug tunnels, moved equipment and people between
bombings, eventually enabling it to reach the important bases in the south of the country, and overwhelm the Americans. In fact, the US military so believed in
the damage it was causing that they reported a far greater number of casualties on the other side than the actual number, which in turn created an illusion of
victory.
</item 5>

<item 6>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
The reward isn’t XP or limited-edition outfits. It’s the play itself.

Don’t mistake the creative abundance (and refusal to wear out one’s welcome) for a short game. Levels are everywhere. Wonder’s map features six worlds, but
levels can also be found in the hub area, along with... to avoid spoilers, let’s just say elsewhere. The familiar rhythms of a Mario game have been broken, with
bosses appearing without warning, some worlds ending with no boss fight at all, and the occasional surprise stage that materializes like a mirage.

Whether or not Super Mario Bros. Wonder is the unofficial Super Mario Bros. 5 that dorks like me have long wanted, I’ll leave to the forums. But I will say
this: What a joy it is to play a Mario game and not already know how to read it, to not have my muscle memory do more work than my brain.

With rumors that the Nintendo Switch’s successor could arrive early next year, I would be fine if Wonder were this console’s last big release.
</item 6>

<item 7>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
Mario has been stomping Goombas, smashing blocks and running from left to right for damn near 40 years. How is Nintendo supposed to keep its classic side
scroller feeling fresh after all this time? First, you shift the location to a brand new kingdom. Next, you introduce a bunch of new enemies and power-ups. But
what really pushes things over the top is the introduction of a new mechanic that turns everything you think you know about Mario games on its head. What you
get is Super Mario Bros. Wonder, a game that dazzles and delights while living up to its name in a variety of ways.

Warning: This review includes some light spoilers, including the number of worlds and descriptions of some hidden levels.

The game starts simply enough with Mario and crew (Luigi, Peach, Toad, Yoshi, Nabbit and, for the first time, Daisy) visiting Prince Florian of the Flower
Kingdom.
</item 7>

<item 8>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
For a moment, Mario gets to be the background.

The brilliance of Super Mario Bros. Wonder is that the choice is one of “and,” not of “or.” The traditional and the topsy-turvy coexist. Across six worlds, the
creators of Wonder offer a menu of familiar stages that, should you like, can be prepared with extra spice — or paired with the family-friendly equivalent of
ayahuasca. That particular drug comparison isn’t flippant: At one point Toad licks the ol’ Wonder Seed, and suddenly he’s riding a dragon.

Wonder Seeds can add a splash of difficulty, but help is perpetually available in a fashion that’s considerate rather than patronizing. Gone are time limits.
Extra lives can be purchased at a low cost with the game’s abundant purple currency.
</item 8>

<item 9>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
With the fence as protection, manned deployment for Gaza border settlements was cancelled, (in any case, these had been reduced immediately after Operation
Protective Edge), units deployed in the area were reduced, replaced with cameras and other electronic means.

"When relying on technology, the expectation is that it will warn of the dangers and threats," Barnea says. "When the thinking is that you don't need soldiers
because there are monitors, you expect in advance that you will receive the warning about the threat via the technological means and no one imagines a situation
in which the observation array would be neutralized. On the contrary, it is seen as invulnerable. The problem begins when the enemy is also exposed to these
means: RCWS are great, they are important and cost millions, but they are visible to everyone, and everyone knows where they are. Once you begin believing that
the fence will stop all the relevant threats, you think even half a battalion on standby is enough.
</item 9>

<item 10>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
The friendly little flowers scattered across each level will even shout words of encouragement or funny quips as you run by. But the impressive part is that,
even in a relatively straightforward platformer like this, there’s a sense of community that makes this world feel more lived in than a lot of epic RPGs.

You’ll find a number of familiar baddies along with some new foes across an incredible range of environments and levels. Wonder features six main worlds each
with a distinctive theme. But within those, you’ll still run into reimagined haunted houses, pirate ships, underwater stages and more. One twist for this game
is the addition of badges, which are earned by completing specific levels and some may even be required to find secrets or reveal alternate exits. Some allow
you to jump farther or float, while others make extra coins appear. There are even protective badges, like the one that automatically saves you if you fall into
lava or poison.
</item 10>

<item 11>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
Since they’re meant for both experienced gamers and children who might be new to the franchise, they often locked more challenging levels behind the story’s
completion. This meant the beginning of the game could be a slog as you rushed through easier levels to get to the more challenging bits. But with the addition
of difficulty ratings and hidden paths that lead to 5-star levels long before you finish the game, there isn’t the same rush to get to the “good stuff.” And I
should say that 4- and particularly 5-star levels are balanced just right. Completing one feels like a rewarding challenge, without crossing over into
punishing.

I do have some very minor complaints about things like mummy enemies (pulling their wraps feels a bit tedious) and I fear the Elephant Suit might be a bit
overpowered in comparison to the Drill Hat. The 5-star levels and rhythm stages are also so good I wish there were more of them, I just can’t get enough.
</item 11>

<item 12>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
Many gimmicks in Super Mario Bros. Wonder could be stretched to fill entire games, but here, we’re lucky to see them last a few minutes.

For example, one stage might feature platforms that drop when you step on them. The next stage will feature platforms that drop, but only after you’ve jumped on
them a certain number of times — a countdown clock at their center. After that, the stage will have platforms made of batteries, each dropping as it runs out of
energy. And then, to wrap things up, there will be a stage in which you build the stage out of huge batteries of different shapes, the platform rapidly growing
and shrinking as it skims above a yawning abyss.

In the current era of AAA “forever games” filled with endless lists of chores and artificial rewards, Wonder’s willingness to juice each idea of its fun, then
toss the rind in the trash, is a potent alternative. The reward isn’t XP or limited-edition outfits. It’s the play itself.
</item 12>

<item 13>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
A comprehensive study conducted on intelligence failures in the national arena, from the fall of the Iron Curtain in 1989 to 2010, showed no improvement in
providing or thwarting warnings about strategic surprises, even if the means of gathering information had improved. Four years after signing the study, former
US President Barack Obama admitted that US intelligence had not correctly assessed the severity of the threat of large parts of Iraq and Syria being occupied by
ISIS.

"No matter how technologically advanced your army or how effective your intelligence gathering system, identifying strategic surprises is a human process that
depends on analyzing what is called, in the intelligence community, 'weak signals,'" Barnea says. "These are pieces of relevant information that have been
conveyed to the organization, but because they are low-key, or because of the information overload around them, the organization fails to identify and interpret
them correctly."
</item 13>

<item 14>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
When we award the Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth
fitting into your schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .

But, if you’re curious about the “Wonder” — if you’re not too precious about video game tradition — you can find within each Wonder stage a Wonder Seed, a
Mario-sized ball of botany that morphs the environment into something indeed quite wonderful. Like a musical number.

To choose wonder is to flood the atmosphere with lava-lamp plasma, send gravity into convulsions, or transform your hero into any variety of creatures — or even
inanimate objects. As my stoned college roommate once postulated while ripping an apple bong: “You always see the scenery, but have you ever wanted to be the
scenery?” Reader, he dreamt so we could live. For a moment, Mario gets to be the background.

The brilliance of Super Mario Bros.
</item 14>

<item 15>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
It provides a sense of personal security that will allow this beautiful region to continue to grow."

"The concept underlying the construction of an advanced technology fence relates to the Second Lebanon War, when Hezbollah surmounted a high fence with a
ladder," says Yehoshua Kalisky , senior researcher at Tel Aviv University's Institute for National Security Studies (INSS). "This was the reference scenario.
There was no thought that they would use aircraft here to cross it or that they would come with a heavy machinery, and simply breach it."

The illusion of superiority

On the morning of Saturday, October 7, the above-ground section of the barrier turned out to be completely insubstantial, as was its fundamental concept of
defense. Using drones easily purchased on the Internet, Hamas disabled both the cameras transmitting images to control room monitors in real time, and the (See
and Fire) long distance stationary remote controlled weapon stations (RCWS).
</item 15>

<item 16>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
To survive after the Wii U, Nintendo had to bring together its console and handheld designers and create something unlike anything on the market, without
sacrificing what had gotten the company to that point. As the sun sets on the Switch, after an unprecedented run of success, along with arguably the best
entries in many of the company’s biggest franchises, we get Super Mario Bros. Wonder.

Like the Switch itself, Wonder is a collision between the traditional and the new. A game that’s the same as it ever was and nothing like Mario has ever been.

Super Mario Bros. Wonder will be released Oct. 20 on Nintendo Switch. The game was reviewed on Nintendo Switch using a pre-release download code provided by
Nintendo. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 16>

<item 17>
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
</item 17>

<item 18>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
In an article five years ago, Ortal, currently in active military service an unavailable for interview, wrote, "Israeli restraint as regards proactive thwarting
of offensive capabilities in the Gaza Strip stems from a clear Israeli strategy that strives to reduce the influence of the enemy on the current routine of life
in Israel, even at the price of worsening of the threat in the future." Ortal pointed out that this policy was natural and that "a Western nation cannot lead
its life in an endless state of emergency. But alongside the understanding of the need for a containment policy, it must be recognized that the risks are high,
as evidenced by the steeply worsening intensity of conflicts between Israel and the terrorist organizations in Gaza."

According to Ortal, in recent decades, Hamas and Hezbollah developed ballistic missiles and terror tunnels in response to Israeli policy that sought minimal
friction with the enemy through separation and withdrawal from the security zone in southern Lebanon, and the Gaza Strip.
</item 18>

<item 19>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
But then Bowser barges in and steals a Wonder Flower, which somehow allows him to merge with Prince Florian’s castle to create a floating mecha fortress of
doom. From there, your job is to collect Wonder Seeds (this game’s version of stars and shines) as you help the Florians restore order to their troubled land.

Screenshot by Sam Rutherford/Engadget

Right away, this has some subtle but important implications for the rest of the game. The first is that you immediately Wonder Flowers have wild and
unpredictable effects. The second is that, because you’re not simply recusing a princess trapped in a castle, the whole Flower Kingdom is working with you to
take down Bowser. Sometimes that means you might be rescuing some trapped miners. But other times the Florians are the ones helping Mario (who also has a new
voice actor for the first time) by rebuilding a bridge or donating a Wonder Seed at the beginning of a new world.
</item 19>

<item 20>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
Giant, sudsy, rainbow-tinted bubbles fill a stage and burst through the ceiling; a colossal snowball knocks down a flagpole, extending the stage beyond its
official conclusion.

This is the most significant difference between 1985 and 2023: Mario’s creators have joined in the fun of breaking the machine.

Play Mario for the first time a second time

Middle-aged Mario fans (read: me) have speculated since its announcement that Wonder could be the first “true new Mario game” since Super Mario World in 1990.

To younger (or just less obsessive) readers, that theory might sound strange. Nintendo has released many iterative entries of Mario — including the cheekily
named New Super Mario Bros. series. However, for the village elders, the first four 2D Mario games stand apart.

Mario multiplayer Wonder shines as a solo experience, but like other recent 2D Mario games, Wonder allows up to four players to play together. Multiplayer is
both a delight and utter chaos.
</item 20>

<item 21>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Published by Globes, Israel business news - en.globes.co.il - on November 5, 2023.

© Copyright of Globes Publisher Itonut (1983) Ltd., 2023.
</item 21>

<item 22>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
At that time, the Ministry of Defense claimed it would be integrated into the "Smart and Lethal Border" project that was being tested along the northern border
of the Gaza Strip which, the Ministry of Defense stated, included mobile robots and military drones for carrying out defense missions, without endangering
soldiers' lives.

At the time of the completion of the fence, Prime Minister Benjamin Netanyahu, then in the opposition, referred mainly to the below-ground aspect, saying that
"Any time Hamas terrorists have tried to penetrate the border settlements through the tunnels, they were terminated underground. The below-ground barrier
surrounding the Gaza Strip has already saved many lives." Then-Minister of Defense Benny Gantz said, "The barrier, which is a superior initial technological and
inventive project that sets an iron wall, sensors and concrete between it and the residents of the south. It provides a sense of personal security that will
allow this beautiful region to continue to grow."
</item 22>

<item 23>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Matania explains that the IDF has always advocated technological advancement as part of a concept that values quality over quantity. "This existed even during
[Israel’s first Prime Minster David] Ben-Gurion’s time, because it was clear that we could not defeat the enemy in terms of quantity, and it also integrated
well with saving human lives - an important pillar in the security concept - but at that time, innovation was expressed in tactical issues. After the Yom Kippur
War, Israel pulled strongly in the direction of building military technological superiority, and this integrated well with the Israeli economy, which was
gradually opening up to the world, and the computer revolution.

This effort bore fruit as early as 1982, when we proved to the whole world that we could destroy most of the Syrian surface-to-air missile array using
precision-guided weaponry. Israel's security concept was updated by Dan Meridor and Lt. Col.
</item 23>

<item 24>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
On Saturday, October 7, for example, suspicious movement in Gaza convinced the Shin Bet head to send a special team to the southern border, but he was unable to
convince the top IDF echelons to prepare accordingly. To handle those weak signals, Eiland claims, one must use "scenario theory", meaning, taking into account
scenarios that have a low probability of occurring, but with devastating results should they occur, and the simple way to prepare for them.

Eiland explains: "You detect certain noises on Friday night, but conclude that the probability of an attack is low, let's say only 10%. Those who act only on
the probability do not consider the question: if this attack happens - will you be able to live with yourself for eliminating this threat? There’s also a third
consideration, which is ease of effort: what is the effort required of me to prepare for this unlikely but dangerous scenario?
</item 24>

<item 25>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
They told themselves, we have B-52 bombers, there's no way we can't win."

Technological sophistication and the massive investment in intelligence means have greatly increased the IDF's visual intelligence gathering capabilities,
according to former IDF Intelligence Directorate head General (ret.) Aharon Ze'evi-Farkash. "I'm sure it doesn't come at the expense of human sources, but as
time goes by, gathering visual intelligence is easier than human sources and they bring better results. It's hard to bring in a Palestinian 'Ashraf Marwan,' the
agent who passed the information to Israel before the Egyptian attack in 1973. It’s a problem because the human source is essential to provide an interpretation
of the rest of the information that’s received, and to make decisions. Golda knew who Marwan was and expected to hear what he would say about the Egyptian
deployment in the south." At the same time, according to "The New York Times" a year before the attack, the IDF stopped monitoring Hamas' radio communications
last year.
</item 25>

<item 26>
Super Mario Bros. Wonder revitalizes 2D Mario in the Flower Kingdom, where Mario and friends help Prince Florian stop Bowser. Across six worlds, Wonder Flowers
transform levels into wildly inventive experiences—musicals, mazes, races, and more—while badges add customizable abilities and hidden routes reward
exploration. Varied challenges, polished visuals, accessible options, and chaotic four-player multiplayer complement the classic platforming. Reviewers praise
its creativity, pacing, and constant surprises, with only minor complaints about
</item 26>

<item 27>
The article argues Israel’s October 7 defenses failed partly because confidence in its high-tech Gaza barrier displaced troops, preparedness and contingency
planning. Hamas used cheap drones to disable cameras and remote weapons; observation balloons and other defenses were unavailable, while communications were
disrupted. Experts warn that technology cannot replace human intelligence, interpretation of weak signals, redundancy and trained officers. The barrier and Iron
Dome also fostered a false sense of security and encouraged restraint, allowing Hamas to strengthen. The lesson: plan for low-pro
</item 27>

<item 28>
TechCrunch argues startups should pursue seemingly impossible, high-risk problems. Cybersecurity coverage noted Gaza’s wartime connectivity outages, Apple
alerts to Indian politicians and journalists about suspected state-sponsored iPhone attacks, an urgent Atlassian security patch, and an iOS privacy
vulnerability fix. Israel’s tech sector—18% of GDP, 14% of workers, 9,000 startups—faces war disruption after investment had already fallen 73% year over year.
Mobilization affects an estimated 10–30%
</item 28>

<item 29>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Thirdly, as long as the rockets are intercepted in the skies over Israel, and not the skies over Gaza, the Israeli home front is forced to experience sirens,
security rooms and shelters, and disrupted routine living. In other words, even the complete success of the Iron Dome left daily life on the home front in the
hands of the terrorist organizations."

In 2018, Ortal wrote about "the barrier" that, "it would be wrong to assume it will turn out to be more immune than its predecessors. The longer as we delay
cutting the direct connection between the Hamas rockets and those of our other enemies, who make extensive use of this method of operation, and the idea of
attacking our territory, the longer we will be condemned to watch from the sidelines and look at their constant enhancement."

A strategic surprise

In the months leading up to October 7, the former head of the Planning Division, Major General (Res.)
</item 29>

<item 30>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
It’s a mechanic that feels inspired by recent roguelikes, such as Hades, and it does a great job of adding customizability and replayability.

Have you ever thought about what it would be like to hear Piranha Plants serenade you? Screenshot by Sam Rutherford/Engadget

However, the biggest twist in the game is the Wonder Flowers themselves. In addition to the one Bowser stole, there’s also one hidden in almost every stage. And
if you find it, you better be prepared for the unexpected. Touching them transports you to an alternate dimension where the rules of the Marioverse have been
completely rewritten. In one level Super Stars rain down from the sky, while in another you might be transformed into a giant slime. You may also run into
Wonder Flowers which converts the game from a side scroller into a top-down 2D maze or suddenly find yourself the target in a shooting gallery.

Almost every flower is different and the possibilities are seemingly endless.
</item 30>

<item 31>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Iron Dome was so successful it not only supported the decision-making process but fundamentally changed it. Up until October 7, it served as a very successful
plaster to threats to a sovereign state, because what legitimacy would a state leader have for going to war when no citizens were harmed?"

Brigadier General Eran Ortal, until recently the commander of The Dado Center for Interdisciplinary Military Studies, a military research center subordinate to
the Operations Directorate, also believes that various technological measures such as the Iron Dome, and the barrier, influenced decision-making in Israel. In
his estimation, these helped the political echelon conduct a policy of military restraint towards the Gaza Strip, which in turn allowed Hamas to strengthen and
gain offensive capabilities.
</item 31>

<item 32>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
Multiplayer is both a delight and utter chaos. The humanoid characters (Mario, Peach, Toad, etc.) are like M&Ms — they have different exteriors but effectively
play the same. The critters are perfect for players who prefer a little extra help. Nabbit and Yoshi won’t take damage, and the Yoshis have their familiar
tongue attack and floaty jump.

With each Super Mario Bros. on the NES and SNES, Nintendo’s designers learned from the previous entry, cutting what didn’t work, making audacious additions
(there was a time when adding a dinosaur named Yoshi felt like a gimmick!), and gradually accumulating the pieces and tropes that would appear in every game for
the following 30-plus years.

Then, with Super Mario 64, 3D Mario games became the de facto labs for Nintendo’s greatest experimentation: Magical hats! Water guns! Galactic travel! 2D Mario,
conversely, defaulted to a vessel for nostalgia.
</item 32>

<item 33>
In 2023, video games felt unusually vibrant because they defied expectations: big scope didn’t rule out strangeness, and familiar genres often transformed into
something else. Dredge shifted from fishing sim to eerie adventure, Humanity from art project to war game, and Dave the Diver sprawled into restaurant
management, alien hunting, and more. Games kept changing after players started them.
</item 33>

<item 34>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
It is aiming to help any software play nice with ChatGPT and other LLM ecosystems.

What big eyes you have: Adobe continues to push for easier image editing, showing off its Project Stardust as a sneak preview of its next-gen AI photo editing
engine.

Holding back the tide: Creatives across industries are strategizing in a campaign that targets potential corporate abuse of AI technology. The conglomeration is
realistic about the ways that musicians and some other creatives could benefit on an individual level from automating parts of their work. The goal is that AI
tools “become ways for individual humans to make more money, work less, and compete with the corporations that exploit them.”

Tech you can touch

A while back I argued that Apple’s new AR headset is a game-changer for startups. It seems that’s likely the case at the high end. But more in the realm of
affordability, Meta Quest 3 takes a step closer to mainstream AR/VR, Brian reports.
</item 34>

<item 35>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
Almost every flower is different and the possibilities are seemingly endless. In a recent volume of Nintendo’s Ask the Developer, I learned that the team had a
wall of sticky notes with over 2,000 ideas, and after playing Wonder, I believe it. Wonder Flowers feel like they add an extra half a level to every stage;
they’re a delicious dessert on top of an already bountiful meal.

Toad ain't scared of some stormy skies. Screenshot by Sam Rutherford/Engadget

Even without the aid of a Wonder Flower, the sheer variety of level types is impressive. Alongside classic stages that are capped off by grabbing a flag, there
are also races, badge challenges, puzzle levels and more. There are KO Arenas that let you pick your power-up of choice (Fire Flower, Elephant Suit, Bubble
Mushroom or the Drill Hat) before taking down waves of enemies, while Break Time levels provide quick 30-second bursts of excitement. You’ll never be bored,
even if you want a change from standard platform jumping.
</item 35>

<item 36>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
There had been a second line of defense, observation balloons, but for unknown reasons, all three had stopped working some weeks before the attack, and repairs
were postponed until "after the holidays."

Israel’s drone warfare fleet, which is capable of jamming signals of a hostile drone, and the attack drone fleet, known for warfare against incendiary balloons,
also did not work for unknown reasons, and dozens of Hamas drones operated without interruption. The IDF's Iron Beam high energy laser (HEL) interception
system, which was developed for such cases, among other things, has not yet entered into operational activity after many years of development. All allowed the
Hamas terrorists to quickly reach the IDF bases along the Gaza border, disable the information and communications technology (ICT) systems, neutralizing the
ability to call reinforcements without arousing much suspicion at IDF Kirya headquarters in Tel Aviv.

Above all there was a sense of security and belief in technology and the sophisticated barrier’s ability to prevent any form of intrusion.
</item 36>

<item 37>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
Galactic travel! 2D Mario, conversely, defaulted to a vessel for nostalgia.

I can say with confidence that Wonder shares those early games’ inventiveness, and their disregard for what should and shouldn’t be in a Mario game. When
playing Wonder, I’ve imagined how it came to be: In my fantasy, since the ’90s, every time a Nintendo developer had an idea that “didn’t fit the tone” or
“wasn’t Mario enough,” they wrote it into a notebook. And eventually, with no space left, someone had the gall to say, “Let’s turn this stuffed notebook of
chaos into a game. Because why shouldn’t Mario be an elephant? Why shouldn’t Wigglers wear roller skates? And why shouldn’t Luigi skydive?”

Wonder’s creators have so many new ideas to share that their creativity is unapologetically wasteful, which I say as a compliment. Many gimmicks in Super Mario
Bros.
</item 37>

<item 38>
Polygon’s 2023 picks celebrate inventive play and storytelling. **Tears of the Kingdom** tops the list, praised for Ultrahand construction, exploration, and a
richly reimagined Hyrule. **Baldur’s Gate 3** makes player choices and dice-driven stories feel personal; **Alan Wake 2** turns fractured narratives into
dreamlike mystery. **Super Mario Bros. Wonder** refreshes 2D platforming, while **Pikmin 4** charms with
</item 38>

<item 39>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Giora Eiland, held a series of lectures for senior officers on the reasons for the strategic surprise that fell on the IDF in the Yom Kippur War. "Not one of
the officers imagined that 50 years after that mistake, it would repeat itself in exactly the same way," he tells Globes.

The strategic surprise that hit the State of Israel about four weeks ago bears similar characteristics to the Japanese attack on the US naval base at Pearl
Harbor in 1941; to the Argentine surprise attack on Britain's Falkland Islands in 1982; the Al-Qaeda attack on the United States on September 11, 2001; and to
the spread of ISIS throughout the Middle East in 2014.

In fact, Barnea claims, despite the technological progress and sophistication, intelligence officials are questioning whether there really is a trend towards
improvement of early detection and thwarting of strategic threats.
</item 39>

<item 40>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Therefore, such systems always need what’s known as 'redundancy', i.e. backup systems, to make sure there isn’t a single point of vulnerability through which
everything could collapse. The Air Force, for example, has several different models of aircraft just for this. Every plane also has several systems to back it
up."

The Iron Dome paradox

Perhaps more than anything else, the Iron Dome system is representative as the technological response to the threat from Gaza. Matania explains, "The Iron Dome
was built with the strategic vision of giving decision-makers breathing room, to allow them not to react immediately to the rockets, but to have the flexibility
to react at the right time, and in the right place, in a range of ways. But some say its success was paradoxical. Iron Dome was so successful it not only
supported the decision-making process but fundamentally changed it.
</item 40>

<item 41>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 41>

<item 42>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Israel's security concept was updated by Dan Meridor and Lt. Col. Ron Eldadi, with the addition of a fourth component, defense, to the three components of
Israel’s traditional national security doctrine as determined by Ben-Gurion: deterrence, warning, and decisive victory, leading to the development of systems
such as the Iron Dome, and David's Sling (formerly called Magic Wand)."

But, emphasizes Matania, "The IDF senior officers aren’t technologically savvy as a whole, some see these systems as black boxes, and don't always understand
their advantages and disadvantages. At the West Point or Annapolis military academies, it's customary to teach technological subjects as well, because they
understand that the military profession today requires a basic understanding of the field. The correct way to integrate technology with security is to implement
it as part of an operational concept, not as a single component, and to assume that it is not perfect, but has vulnerabilities, and may suffer from system
failures.
</item 42>

<item 43>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
The US had put stock in Israeli intelligence regarding Hamas in recent years and hadn’t monitored it independently.

The human factor

The technological concept is, of course, not limited to the border fence, or to intelligence, and is not just a product of Operation Protective Edge. For years,
the IDF has been praising the ethos of a small and smart army, implicitly if not explicitly. In recent years, it has publicized countless technological projects
and present itself as a high-tech army: establishing a technological division, called Shiloh, to coordinate the development of technologies for all branches of
the army, and with the Directorate of Defense Research & Development (IMOD DDR&D or MAFAT).
</item 43>

<item 44>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
Nostalgia sells in 2023

Epic’s decision to turn back the clock might seem small to anyone who hasn’t dropped in off the Battle Bus, but it’s an interesting reflection of the state of
gaming right now. Games — and gamers’ tastes — are increasingly following the wider entertainment trend of digging up familiar stories and repackaging them.

Game developers seemed to believe for a time that cutting-edge graphics and hyper-realism were what consumers really wanted, but gamers’ appetites have trended
toward retro visuals, nostalgia and familiar game worlds more and more. That lower bar for visual fidelity also opens the doors for inventive indie games that
don’t rely on big budgets to shine, but the world’s biggest game developers are riding the wave too.

This year’s hit new Zelda game Tears of the Kingdom literally built a new game on top of the old one and remains a strong contender for Game of the Year.
Competition is stiff though, more so now that Nintendo just casually dropped Super Mario Bros.
</item 44>

<item 45>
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
</item 45>

<item 46>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
And I’m slightly disappointed the adorable penguins from the movie didn’t make an appearance somewhere in Wonder’s ice levels.

Have you ever seen a Boo this big? Screenshot by Sam Rutherford/Engadget

But on the whole, Super Mario Bros. Wonder is a marvelous game. Its art and animations have a level of polish that’s practically unmatched by rival titles, and
the addition of Wonder Seeds subverts your expectations and keeps this 40-year franchise feeling new and innovative. In a lot of ways, Wonder reminds me of my
favorite 2D Mario game: Super Mario World. While I wish it didn’t take more than 10 years for Nintendo to create a proper sequel to its last mainline
platformer, if that’s what it takes to get a game like this, I’m happy to sit and wonder what’s next for Mario.
</item 46>

<item 47>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
"Despite the clear threat posed by Gaza, the decision makers preferred to avoid a policy that would mean returning a large part of the country's population to
the reality of air raids and disrupted daily routines. The bottom line: the Iron Dome did not change the essential strategic situation; as firepower from the
Gaza Strip developed, so did the terrorist organizations’ ability to control daily life in Israel’s hinterland, hold it hostage, and restrain Israel from taking
proactive measures against them."

"Why didn't the relative success of the Iron Dome translate into the even more important strategic achievement of restoring Israel's freedom of action against
Hamas in the Strip?" asks Ortal rhetorically, and names several factors. "The first, like any other operational system, Iron Dome is also not perfect. The enemy
studies it and develops its own challenges against it, and the decision makers recognized the fact that the State of Israel is not hermetically protected.
Second, the enormous cost involved in deploying and operating [Iron Dome] batteries significantly impedes a policy based on continuous rounds of violence.
</item 47>

<item 48>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
It goes without saying that this wouldn’t have been well received by the mostly Black audience in attendance; Google has pledged to “avoid similar situations as
[it engages] with [merchandise] vendors going forward.”

Anduril’s new weapon: Anduril, the controversial defense company co-founded by Oculus founder Palmer Luckey, has developed a new product designed to take on the
proliferation of low-cost, high-powered aerial threats. Dubbed Roadrunner, the modular, twin-jet-powered autonomous vertical take-off and landing air vehicle —
one version of which is capable of carrying a warhead — can take off, follow and destroy targets or, if there’s no need to intercept the target, autonomously
maneuver back to base for refueling and reuse.

More 23andMe victims: Last Friday, genetic testing company 23andMe announced that hackers managed to access the personal data of 0.1% of customers, or about
14,000 individuals.
</item 48>

<item 49>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Although the situation remains precarious, connectivity eventually was partially restored. There are indications that the U.S. government is putting pressure on
Israel to restore internet connectivity in Gaza.

Meanwhile in India, Apple has notified several prominent Indian lawmakers and journalists of potential state-sponsored attacks on their iPhones, just months
ahead of the country’s general elections. The individuals targeted include opposition leader Rahul Gandhi, key Congress party figure Shashi Tharoor, and leaders
from several other influential political parties.

Atlassian issued a warning about a critical security flaw that could result in significant data loss for its customers. Notably, this product was recently the
target of Chinese state-sponsored hackers. Atlassian has not yet detailed how the flaw can lead to data loss but has urged customers to patch against the flaw
immediately.

There’s more:

About flippin’ time, too: Apple has recently fixed a longstanding vulnerability in its iOS software that undermined a privacy feature. Security researchers
found that the feature, introduced in iOS 14, was not working as intended.
</item 49>

<item 50>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
I expect many players will brag that their favorite badge is the “overpowered one,” which is sort of always true. No matter what you use, you will feel like
you’ve been given an unfair advantage as you casually float over chunks of the stage or vacuum coins through walls. To maintain balance, the designers layered
on new challenges, keeping Wonder within the Goldilocks window. Not too hard, not too easy. Just right.

The wonder of playing Super Mario Bros. in 1985 came from the discovery. Nintendo not only predicted players would climb outside the confines of the level, it
placed shortcuts in the hidden crevices to reward the most rule-breaking players. Badges cleverly build upon that sense of freedom with skills that let you soar
over towering enemies or use that Piranha Plant grappling hook to climb high above the confines of the stage — now a Mario tradition.

And sometimes Wonder goes further. With Wonder Seeds, the levels themselves collapse and contort, disobeying the laws established by decades of Mario games.
</item 50>
=== END ITEM id=702925c9849af21a ===

=== ITEM id=23deecd6b110fd5c ===
Gold sentences and facts:
Sentence 0: The Springboks took a 12-3 lead after 34 minutes when the All Blacks once again failed to release on their goal line.
  Fact 0.0: The Springboks took a 12-3 lead after 34 minutes.
  Fact 0.1: The All Blacks once again failed to release on their goal line when the Springboks took this lead.
Sentence 1: Sensing an opportunity to strike against 14 men, the All Blacks kicked for the corner on a couple occasions out wide.
  Fact 1.0: The All Blacks sensed an opportunity to strike against 14 men.
  Fact 1.1: The All Blacks kicked for the corner on a couple of occasions out wide.
Sentence 2: It comes despite Argentina knocking over the All Blacks last year in Christchurch, as well as a maiden defeat in 2020 in Sydney.
  Fact 2.0: This comes despite Argentina knocking over the All Blacks last year in Christchurch.
  Fact 2.1: This comes despite a maiden defeat in 2020 in Sydney.

Retrieved items:
<item 1>
‘It happens’: All Blacks defend star centre after spray as Cheika heaps pressure on ‘favourites’ New Zealand (The Roar | Sports Writers Blog,
2023-10-18T20:55:55+00:00)
PARIS – The All Blacks have downplayed Rieko Ioane’s gestures towards Ireland fans and retiring great Johnny Sexton, as the three-time world champions said they
have learned to “respect Argentina” ahead of their semi-final on Saturday (6am AEDT).

It comes as Michael Cheika embraced the underdog status and said he was hoping Los Pumas “inspired” Argentina “not by our results but by our ambition”, as the
former Wallabies coach readies for another clash against the All Blacks and a second semi-final.

Facebook Twitter Whatsapp Reddit Email Share

Ioane copped a spray from Sexton following their 28-24 nail-biting win over Ireland.

It came after the lethal back cupped his ear at Irish supporters at the Stade de France after the final whistle, as well as putting his finger to his lips in a
‘shush gesture’.
</item 1>

<item 2>
THE GREATEST! Boks beat All Blacks in instant classic to claim record FOURTH RWC in controversial, dramatic final (The Roar | Sports Writers Blog,
2023-10-28T21:06:03+00:00)
Sam Cane – the All Blacks captain – was forced to watch the match from the sidelines for 53 minutes after having his yellow card for a high shot on Jesse Kriel
upgraded to red. His opposite in the number seven jersey, Siya Kolisi, was later shown a yellow card for a high shot on Ardie Savea, but returned.

Cheslin Kolbe – the magnificent winger who sealed their World Cup triumph four years earlier against England – meanwhile couldn’t bare to watch from the
sidelines after being shown a yellow card for a deliberate knockdown in the 73rd minute.

Advertisement

It was that kind of evening, where the margins were tiny and the outcomes almighty.

“There are no ways I can explain it,” Kolisi said.

“I want to give credit to the All Blacks. They took us to the end, they took us to a dark place. It shows what kind of team they are, to fight with a man down
from early in the game.
</item 2>

<item 3>
Legacy vs ego: The Springboks are playing for South Africa, the All Blacks are playing for themselves (The Roar | Sports Writers Blog,
2023-10-26T22:19:21+00:00)
Pressure? The South African laughs at the notion of what pressure is compared to the inequality and challenges the Rainbow Nation continues to experience.

Advertisement

The question is: how can New Zealand’s All Blacks withstand and overcome the hitherto unshakable wave of momentum and spirit the Springboks play with under
Erasmus in this weekend’s World Cup final?

It would seem that, as the Springboks play for their country, the All Blacks are playing for themselves as much as anyone – and the generation of players and
leaders that will call time on their international careers at week’s end.

The backlash and toxicity that followed their historic home series loss to Ireland was a humbling and public reminder of the expectation of being an All Black.

It’s why Saturday’s World Cup final is personal for the men wearing black.

All Blacks social media managers were forced to delete a thousand comments an hour following the humbling series loss in Wellington.
</item 3>

<item 4>
THE GREATEST! Boks beat All Blacks in instant classic to claim record FOURTH RWC in controversial, dramatic final (The Roar | Sports Writers Blog,
2023-10-28T21:06:03+00:00)
Advertisement

Robertson will have an almighty task on his hand, with multiple generational players including Dane Coles, Sam Whitelock, Brodie Retallick and Aaron Smith to
call time on their international careers. Others like Ardie Savea, Mo’unga, Beauden Barrett and Shannon Frizell will also head to Japan.

While Foster didn’t want to take anything away from the Springboks’ win, he said the game had some issues to sort out regarding the officiating.

“I’m proud of our guys, to go down to that red card so early and fight our way back and give ourselves a chance is pretty special,” the departing All Blacks
coach said.

“I don’t think it went wrong in any clear [place on the pitch], it was a real arm wrestle, both teams have their moment, incredibly proud of the way we fought
and to get within a whisker of pulling it off is heart-breaking.
</item 4>

<item 5>
THE GREATEST! Boks beat All Blacks in instant classic to claim record FOURTH RWC in controversial, dramatic final (The Roar | Sports Writers Blog,
2023-10-28T21:06:03+00:00)
The penalty allowed Pollard to step up and bang over three points.

The All Blacks were on the backfoot much of the opening quarter and, after Ethan de Groot was pinged for not rolling away, the Springboks moved further ahead
after 12 minutes.

A wicked bounce following a lovely Jordie Barrett chip kick denied Savea a try soon after. But the All Blacks were on the scoreboard via Mo’unga moments later
as Barnes was playing advantage.

But the Springboks restored their six-point lead soon after as Savea was pinged for not releasing. Barnes later apologised, with the No.8 having a split-second
separation.

The Springboks’ rush defence caused the All Blacks problems all evening, as Damian de Allende and Kriel forced their opponents into errors. Will Jordan, the
impressive young outside back who scored eight tries, had a difficult night and was replaced midway through the second half.
</item 5>

<item 6>
‘It happens’: All Blacks defend star centre after spray as Cheika heaps pressure on ‘favourites’ New Zealand (The Roar | Sports Writers Blog,
2023-10-18T20:55:55+00:00)
The All Blacks are 18-point favourites for the opening semi-final.

It comes despite Argentina knocking over the All Blacks last year in Christchurch, as well as a maiden defeat in 2020 in Sydney.

“The past sets us up beautifully for both teams,” Foster said.

“We do know each other but we don’t know each other terms of a Rugby World Cup, so at this stage in the tournament it’s new territory for us and as we’ve seen
World Cups are very different.”

“We have learnt to greatly respect Argentina. They have a rich history of overachieving at the World Cup and have done a fantastic job to get here at the same
level we are, so it is going to be a heck of a game.”

Advertisement

Foster said the All Blacks, who suffered a shock semi-final loss to Eddie Jones’ England in 2019, never consider themselves favourites.

“Firstly, you’ve never heard us say we’re favourites,” he said.
</item 6>

<item 7>
THE GREATEST! Boks beat All Blacks in instant classic to claim record FOURTH RWC in controversial, dramatic final (The Roar | Sports Writers Blog,
2023-10-28T21:06:03+00:00)
Minutes later and Kolisi was off, as he cannoned into Savea. He would later return, much to the anger of the New Zealanders in the crowd who were calling for
justice.

Sensing an opportunity to strike against 14 men, the All Blacks kicked for the corner on a couple occasions out wide. It came back to haunt them, as their
usually silky and composed skill sets failed them.

That much was true when the TMO intervened after Smith thought he had a try in his final Test, but an error at the lineout cancelled out the five-pointer.

Advertisement

Eventually the All Blacks did have a try, as Mark Telea, the All Blacks’ best and biggest attacking threat all night, managed to get on the outside and draw in
two defenders before offloading to Beauden Barrett. But Mo’unga missed the conversion to leave them trailing by a point.
</item 7>

<item 8>
Legacy vs ego: The Springboks are playing for South Africa, the All Blacks are playing for themselves (The Roar | Sports Writers Blog,
2023-10-26T22:19:21+00:00)
The All Blacks will experience a changing of the guard next season.

Indeed, the All Blacks’ social media channels described the team selection for the World Cup final as the “Last Dance”.

2015 World Cup winner Dane Coles will call time on his career, while his tight-five teammates Brodie Retallick and Sam Whitelock, who is bidding to become the
first player to win the Webb Ellis Cup for a third time, will head overseas.

Fellow World Cup winners Aaron Smith and Beauden Barrett will also head to Japan.

Coles, who was labelled by Samisoni Taukei’aho as a “Grandad” type figure in the All Blacks, has even been denied the chance of a farewell send-off after
missing selection.

Advertisement

“Yeah, tough,” said coach Ian Foster of the conversation with the 36-year-old around leaving him out.
</item 8>

<item 9>
‘It happens’: All Blacks defend star centre after spray as Cheika heaps pressure on ‘favourites’ New Zealand (The Roar | Sports Writers Blog,
2023-10-18T20:55:55+00:00)
Advertisement

“In the game in 2020 there were things you could pinpoint. You can’t say that one game means we can do it as there are a lot of games where we haven’t.

“That moment has to be just a part of it. What we have done since then, all the success and failures [matters in our preparation]. The other team are heavy
favourites, everyone is expecting a New Zealand and South Africa final. We just have to focus on what is required.”

Cheika has maintained that his Los Pumas side was too tight earlier in the tournament but has begun to free themselves up since qualifying for the knockout
stages – and rewarding their fans by doing so.

On inspiring the country?

“It’s not easy,” he said.

“We want to inspire not just by our results but by our ambition, by our ability to get back up and overcome obstacles.
</item 9>

<item 10>
‘It happens’: All Blacks defend star centre after spray as Cheika heaps pressure on ‘favourites’ New Zealand (The Roar | Sports Writers Blog,
2023-10-18T20:55:55+00:00)
“Firstly, you’ve never heard us say we’re favourites,” he said.

‘We know these games are do or die. We’re going to have to improve our performance. The stage gets bigger at this time in the tournament and you’ve got to grow
your game. That’s our strong focus. The best team on the night wins – Argentina has done that to us.”

Cheika however was happy to remind the All Blacks who were favourites.

“”New Zealand has always been an example in rugby, a benchmark. They make you think of high-level skills in a really open game but there are always threats in
the lineout, mauls and rucks,” said Cheika, whose Wallabies lost in the 2015 final.

“You have to take the moments you are in the game and see them coming at you at different times.

Advertisement

“In the game in 2020 there were things you could pinpoint.
</item 10>
=== END ITEM id=23deecd6b110fd5c ===
