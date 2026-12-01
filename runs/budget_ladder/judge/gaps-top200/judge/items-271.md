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

=== ITEM id=271ea0adfecb73b0 ===
Gold sentences and facts:
Sentence 0: "And if the Braves let this be the story of their series, that's on them.
  Fact 0.0: A quoted speaker says that if the Braves let this be the story of their series, that is on the Braves.
Sentence 1: But while Nocturne could have easily settled and coasted on classic Castlevania vibes, the new show steps its game up considerably by using the franchise’s iconic lore to challenge your understanding of what it truly means to fight for freedom, equality, and fraternity.
  Fact 1.0: Nocturne could have easily settled and coasted on classic Castlevania vibes.
  Fact 1.1: The new Nocturne show steps its game up considerably.
  Fact 1.2: The new Nocturne show uses the Castlevania franchise's iconic lore.
  Fact 1.3: The new Nocturne show uses the franchise's iconic lore to challenge the viewer's understanding of what it truly means to fight for freedom, equality, and fraternity.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
Twitch’s money guy talks about the revenue split controversy and its monetization long game (TechCrunch, 2023-10-26T22:28:10+00:00)
I have to wonder if those decisions to change these policies were in response to competition from other platforms.

I would say it this way: I think they are an acknowledgement, and maybe a closer connectivity to the community via Dan specifically. I credit Dan in his short
time as CEO to really make some big, hard decisions. Both the launch of Partner Plus, as well as simulcasting, the embed stuff we talked about in the keynote —
these are three things that I think are very much an acknowledgement of the feedback from the community. We’ve made that change, so I wouldn’t call it out of
competitive pressures. I would call it out of focus on the community.
</item 2>

<item 3>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
What difference does it make if something scores highly on some arbitrary rubric if it doesn’t resonate with the people in your community? And so I look at
year-end lists like these as a kind of menu, boards of fare that clever game masters can use to pick just the right flavor for a given table.

For me this year was all about reconnecting with the other dads in my neighborhood after years spent locked inside during the pandemic. I spun up a Discord that
we used to organize friendly games of Call of Duty’s DMZ mode, organized a few visits to the local brewery to catch up make new connections, and generally just
tried to get awkward, middle-aged men accustomed to seeing each other socially again. One night I decided to bust out Twilight: 2000, and it was an instant hit.

Twilight: 2000 is a game about surviving in the aftermath of a fictional nuclear conflict in the heart of Europe. It’s an alternate history where the Cold War
went hot, swallowing up an entire United States Marine division.
</item 3>

<item 4>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
When the Phillies beat the Braves in Game 4 to eliminate Atlanta and advance to the NLCS, players in the Philadelphia clubhouse celebrated by repeating, "Atta
boy Harper."

While the comments became a spark for the Phillies, it also became a subject of controversy. Players, including the Blue Jays' Kevin Gausman, decried the
situation as a mistake by Mintz to report the comments, which were said out loud in the locker room rather than said in an interview setting. Others defended
the situation, saying that anything in the clubhouse is open to be reported on.

MORE: Why Arcia's comments motivated Harper after NLDS Game 2

But perhaps the biggest backlash came from MLB Network's Alanna Rizzo, who blasted Mintz on "High Heat" for reporting on the incident. Following a BBWAA
statement, Rizzo both publicly and privately apologized to Mintz for her reaction.

Here's what you need to know about the controversy.
</item 4>

<item 5>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
stott grand slam w/ no commentators thx to ESPN's dolby 5.1 mix pic.twitter.com/2vhUzWKpup — jaiden (@steph_turkey) October 5, 2023

“I yelled at the dugout and couldn’t really hear myself,” Stott said, “so I knew the crowd was loud. Any time we get to play here, you know it’s going to be
loud from the very first pitch. I wouldn’t want to play anywhere else. It’s a phenomenal time every time we take the field here in the postseason.”

“I’ve always said it, we’ve got the best fans in baseball,” Bryce Harper added. “It’s an amazing place to play.”

(Top photo of Game 2 of the Wild Card series between the Marlins and the Phillies at Citizens Bank Park on Wednesday: Rob Tringali / MLB Photos via Getty
Images)
</item 5>

<item 6>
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
</item 6>

<item 7>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
To survive after the Wii U, Nintendo had to bring together its console and handheld designers and create something unlike anything on the market, without
sacrificing what had gotten the company to that point. As the sun sets on the Switch, after an unprecedented run of success, along with arguably the best
entries in many of the company’s biggest franchises, we get Super Mario Bros. Wonder.

Like the Switch itself, Wonder is a collision between the traditional and the new. A game that’s the same as it ever was and nothing like Mario has ever been.

Super Mario Bros. Wonder will be released Oct. 20 on Nintendo Switch. The game was reviewed on Nintendo Switch using a pre-release download code provided by
Nintendo. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 7>

<item 8>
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
</item 8>

<item 9>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
One of those 10,000 Rakes definitely belongs to Royce Lewis. 💪 pic.twitter.com/3gRJp2i8eb — MLB (@MLB) October 3, 2023

Our take: We have only a small sample of postseason games at Target Field, but, boy, Twins fans can make some noise. After Game 1 against Toronto, Twins manager
Rocco Baldelli said, “I thought the place was going to split open and melt, honestly. It was out of this universe out there on the field. The fans took over the
game. They helped us win today.” The next day, they did it again.

Advertisement

Early in Game 2, Correa told Sonny Gray that, because of the crowd noise, Jays baserunners couldn’t hear their third-base coach screaming, “BACK!” So, with
Guerrero on second and a full count to Bo Bichette, they executed a perfect timing pick.
</item 9>

<item 10>
Castlevania: Nocturne is a revolutionary epic that does the franchise’s best games justice (The Verge, 2023-09-28T20:06:12+00:00)
Nocturne reworks a number of Castlevania’s classic supporting characters like Maria — who fights using reimagined versions of the Four Sacred Beasts — and
empathic singer Edouard (Sydney James Harcourt) to brilliant effect. But out of all the show’s old but new faces, ferrokinetic Vodoun practitioner Annette
(Thuso Mbedu) stands out because of how strongly the show introduces her as a woman whose Haitian identity is what makes her able to understand the situation
over in France with an exacting kind of clarity.

It’s through Annette and the show’s exploration of Afro Caribbean syncretism that Nocturne expands the boundaries of Castlevania’s magical mythology, which is
touched on heavily throughout the season’s eight episodes. Small nods to the video games and gnarly beheadings abound, particularly in the Powerhouse
Animation-produced show’s bigger hyperkinetic brawls between its heroes and hordes of horrific creatures.
</item 10>

<item 11>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The game improves upon Star Wars Jedi: Fallen Order in every conceivable way, with a more entertaining, action-oriented start and a ton of aerial movements and
lightsaber stances that make you feel even more like a seasoned Jedi Knight. Quality-of-life improvements like fast travel make the game less frustrating to
play, while the new locales packed with hidden collectibles and upgrades make exploration more rewarding.

But what makes Jedi: Survivor truly special isn’t this crude matter, but its luminous heart. You feel it in the memorable characters you meet on your galactic
journey, be it the people you help or the friendships you forge and reconcile with. It’s in the classic, crowded cantina where you actually want to go check in
with the barkeep. It’s in the tactile, reverent way you craft your lightsaber. And it’s in the kinetic set-pieces that remind you of the serials Star Wars was
originally inspired by. At its best, you really can feel the Force around you. —CA

31.
</item 11>

<item 12>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
What’s more, Larian had two years of player feedback with which to build its new masterpiece. That masterpiece launched in August, and it garnered the kind of
attention that catapults a game from niche interests to widespread acclaim.

Old CRPG fans finally came home, the Mass Effect generation has discovered a new kind of RPG to sink its teeth into, and D&D fans have found an exceptional
digital version of their beloved tabletop game to play alone or with their party in co-op.

Like a good DM, Baldur’s Gate 3 teases out story beats that feel personal to you, cleverly luring you into experiences that seem like they wouldn’t make sense
in anyone else’s campaign. Every act delivers quiet, memorable character moments and anxiety-inducing battles. All of these situations feel organic, allowing
Baldur’s Gate 3 to replicate, perhaps as closely as a video game can, Dungeons & Dragons’ best feature: the intoxicating sense that anything could happen at any
moment.
</item 12>

<item 13>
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
</item 13>

<item 14>
The best new TV series on every streaming service (Polygon, 2023-10-25T16:09:11+00:00)
Castlevania: Nocturne picks up three centuries after the original, and while Trevor and Sypha may be dead, their legacy lives on in the series’ new protagonist,
Richter Belmont. Set amid the French Revolution, Nocturne follows Richter as he is enlisted by a young sorceress named Annette to fight against a conspiracy of
aristocrats who have allied themselves with a powerful enemy known as the Vampire Messiah. Haunted by the death of his mother at the hands of a mysterious
vampire named Olrox, Richter must call upon every ounce of his courage to face this new darkness and assume his birthright as a Belmont. Castlevania: Nocturne
is a terrific installment in the franchise that meets and exceeds the original Castlevania at its best. From its brilliantly realized character designs and
exhilarating action sequences to its beautiful score and nuanced take on real-life revolutions, the series is both an excellent continuation and fantastic entry
point for new audiences.
</item 14>

<item 15>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Galaxy-spanning faction quests give you plenty to do, but it’s the side quests that really make you feel like the captain in something Star Trek adjacent:
generation ships and superhero hideouts and colonies of clones. There’s good sci-fi here for those willing to make the journey.

It’s true that the game oversold the idea of a galaxy with over 1,000 planets, a number that pales in comparison to the game’s most obvious competitor, No Man’s
Sky. It’s a shame this became so much of the focus thanks to Bethesda’s marketing, because that same focus obscured the absolutely fascinating new game plus
mode at the game’s heart. Consider this: No Man’s Sky is the game that realizes the universe’s infinite number of planets, while Starfield realizes the
universe’s infinite number of possibilities. —Clayton Ashley

33.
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
Castlevania: Nocturne is a revolutionary epic that does the franchise’s best games justice (The Verge, 2023-09-28T20:06:12+00:00)
Part of / The best entertainment of 2023

Netflix’s first Castlevania animated series excelled by balancing its quiet, beautifully performed moments of human drama with explosive and artful action set
pieces dazzling enough to evoke the feeling of playing Konami’s classic side-scroller for the first time. Despite the first show’s strengths, its regular issues
with pacing and effectively cultivating characters from season to season made the idea of Netflix keeping the vampiric daddy issues ball rolling with
Castlevania: Nocturne — a new spinoff series from executive producer Clive Bradley and co-directors Sam Deats and Adam Deats — a dubious one.

Nocturne both looks and feels a lot like its predecessor in terms of its focus on a tortured scion waging war against machiavellian, bloodsucking ghouls who
fancy themselves undead gods who walk among mortal livestock.
</item 17>

<item 18>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
All that, and it fits in my pocket.

What Dust Remains

Danny Quach, Digital Thiccness, TTRPG writer, designer, and performer

Despite my generally sunny disposition, big smile, and boisterous laughter (as well as being deemed the internet’s emotional support himbo), I love all of my
emotions — the good, bad, and ugly. I love emo/screamo/post-hardcore music and exploring the darkness through lyrics. I love the gothic and macabre, finding
comfort in losing something you once had. I love horror movies and the inherent queerness of being an outcast being pushed to their limits. And I love games
that explore themes of melancholy and loss. Enter: What Dust Remains by 2022 Diana Jones Emerging Designer award winner Bianca Canoza — aka Momatoes.
</item 18>

<item 19>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
There’s a visible growth in her arc especially considering her profession as a journalist. Yes, she’s Peter’s love interest, but that’s not everything she’s
there for. Players can easily see it happening throughout the game’s duration.

The verdict?

ADVERTISEMENT Article continues below this ad

It’s obvious to expect that a lot of fans who didn’t like MJ’s missions in the first installment won’t like her this time as well. But considering how she was
before and how she’s in Spider-Man 2, the overall change is quite praiseworthy. Things are different this time, thankfully.

MJ’s missions are now having some actual meaning attached to them rather than acting like fillers. Players who want to have a few interesting moments aside from
the main quests featuring Miles and Peter can have a sense of finishing well-designed stealth quests. Mary’s gameplay missions end up increasing the overall
quality of Spider-Man 2.
</item 19>

<item 20>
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
</item 20>

<item 21>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Triangle Agency

“I laughed so hard my face hurt.” —me, 10 minutes after my first session of Triangle Agency

I love a game with style and a clear, fun point of view, so I’ve been a fan of Triangle Agency since I picked up its player guide in beta form earlier this year
(to prep for writing a published adventure for the game). Written in the form of a cheerful, slightly threatening employee handbook, the Field Agent Manual
guides you through the creation of your supernaturally powered character, then gets you ready for your role finding and containing Anomalies that threaten the
nature of reality. After your team’s morning meeting, of course.

Beyond the style of the materials, though, playing the game was an absolute blast. The mix of mundane life, weird occurrences, and corporate BS created a
fast-paced game experience that was playful and easy to understand (just count those threes!
</item 21>

<item 22>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The game is utterly devoted to giving the players the feeling of playing a hero in the Marvel universe with tons of cool powers and power categories based on
key Marvel heroes like Spider-Man and the Hulk. The system is easy, streamlined, and really carries the four-color comic book flavor. Probably one of the
coolest aspects of the game is that while there is an exhaustive list of Marvel heroes and villains at the back of the book, you can create your own hero with
their own power set and use that “bestiary” of heroic and villainous figures as allies and enemies in your own heroic adventures. For those of us who’ve always
wanted to make their own X-Gene Mutant, Spirit of Vengeance, or Spidersona, this is a must-have book that will bring hours of enjoyment.

Masks of the Masks

Superhero comics, for all their many flaws, remain my life’s great passion.
</item 22>

<item 23>
Diablo 4 season 2’s biggest draw is its quality-of-life updates (Polygon, 2023-10-04T20:01:00+00:00)
Diablo 4’s Season of Blood brings some cool new vampire powers into the fold, but the real star of the action game’s second season is its sweeping
quality-of-life changes. Players will now have an easier time leveling up, gaining quality loot, and just navigating the open world of Sanctuary.

Game director Joe Shely and associate game director Joe Piepiora sat down to do a roundtable interview with Polygon and other outlets ahead of Blizzard’s Oct.
4th livestream, and gave additional context to Nightmare Dungeon changes, Renown, and more.

One of the most notable changes for players in Diablo 4’s second season update will be an increase in experience gains. Blizzard claims players will be able to
reach the level cap of 100 about 40% faster than in Season of the Malignant — which already increased experience gains compared to Diablo 4’s launch. This
process should be much smoother for players as well, as monsters will now match their levels between 55 and 75.
</item 23>

<item 24>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
The clever folks behind Spider-Man got around the strict content standards of their network with a loophole that might be even creepier than how vampires
normally feed: by giving him little suckers on the palms of his hands that drain victims of “plasma.”

Hilariously, a creative application of vampirism would be how the show would later adapt another villain normally too violent for kids TV: Carnage, a serial
killing symbiote who now “drained” his victims’ “life force” instead of cutting them to bits.

Spider-Man: Across the Spider-Verse: Miguel O’Hara

Miguel O’Hara, the Spider-Man of 2099, is one of Spider-Man: Across the Spider-Verse’s big enigmas. Comics readers will know plenty about his whole deal, but
the movie doesn’t really explain much — except for a brief scene where he’s shown to have fangs, and an offhand reference that he is kind of a vampire? Sure,
he’s a jerk, but he’s still kind of cool.
</item 24>

<item 25>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Almost every champion has felt viable throughout the year — no small feat for a game with over 140 playable characters — and it’s led to great fun and variety
on the solo queue ladder and in professional play, where an exciting Worlds just wrapped up.

But there’s another reason League had an outstanding 2023: Arena, a new game mode introduced during the game’s summer event. Arena is a 2v2v2v2 battle mode with
fast-paced chaos, using League’s roster of champions in a more approachable and containable setting (and with less rage-inducing teammates). The mode was
removed after the conclusion of the summer event, but is reportedly returning soon. It can’t possibly come soon enough; I know how I’ll be spending a good chunk
of my winter. —Pete Volk

Related Arcane is officially League of Legends canon now

41.
</item 25>

<item 26>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
As you collect orbs, you thread together puzzles that will have you weaving in and out of realms in a truly mind-bending experience.

Created by Geometric Interactive, a studio founded by developers who previously worked on Limbo and Inside, Cocoon’s brain teasers unfold in a dark sci-fi
world. The game goes light on a story that combines biological and mechanical philosophies alike. As you make your way through, you’ll hear the hum of engines
and the moist squishy sounds of unknown creatures’ moving flesh.

Cocoon has one-off puzzles that are downright brilliant, but what makes it truly great is the sum of its parts. The pacing of each section feeds smoothly from
one challenge to the next. Like the best puzzle games, Cocoon presents instances where an earlier brain teaser might serve as an unsaid tutorial that teaches
you a step for a later, more complicated puzzle. Cocoon presents challenges, but it’s also just a joy to play. It is one of the most memorable puzzle games I’ve
ever played.
</item 26>

<item 27>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
I got caught up in the heat of the moment."

"What I said was completely off base and I've had an interesting 24 hours and I've learned a lot more and I apologize to Jake. I talked to him already, I
apologized to him privately and I also apologize to him publicly," Rizzo said. "They do a good job in the clubhouse and I was completely inaccurate in my
assessment of what went down there."

Alanna Rizzo gave "a very heartfelt apology to Jake Mintz and the entire BBWAA" pic.twitter.com/rT9tjSWLY3 — Awful Announcing (@awfulannouncing) October 13,
2023

Mintz, though calling her initial comments "incredibly hurtful/uncalled for," wrote on X saying that he was "glad she apologized," and asked people not to toss
hate to her.
</item 27>

<item 28>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
When we award the Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth
fitting into your schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .

But, if you’re curious about the “Wonder” — if you’re not too precious about video game tradition — you can find within each Wonder stage a Wonder Seed, a
Mario-sized ball of botany that morphs the environment into something indeed quite wonderful. Like a musical number.

To choose wonder is to flood the atmosphere with lava-lamp plasma, send gravity into convulsions, or transform your hero into any variety of creatures — or even
inanimate objects. As my stoned college roommate once postulated while ripping an apple bong: “You always see the scenery, but have you ever wanted to be the
scenery?” Reader, he dreamt so we could live. For a moment, Mario gets to be the background.

The brilliance of Super Mario Bros.
</item 28>

<item 29>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The hardcore football fans are pretty much done with the NFL harping about Travis Kelce and Taylor Swift. Reality TV star Rachel Lindsay, a longtime NFL fan,
recently slammed the “obnoxious” coverage, highlighting the “exhausting” uptick in Swifties obsessing over football. But that’s just one example of how fans are
finding this fixation a little too disrespectful towards the sport.

America’s Favorite Video Today

From the league’s humble beginnings in 1920 to the $18 billion juggernaut that it is today, the ride has been rocky with more than just a few small bumps along
the road. But with the ambitious target that NFL Commissioner, Roger Goodell, has set for 2027, is there a new strategy in the 104-year-old league’s master plan
to dominate the world sporting scene?

Why the ‘Traylor’ saga will be the key to Roger Goodell’s $27 billion target?
</item 29>

<item 30>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
There’s also communication where grandma and grandpa are sitting at the kitchen table, and I think AR starts to support that vision of some people are on VR
devices, some people are on AR devices. You can either put grandma and grandpa in the chair, or you can go to the favorite family destination. So I think it’s
very interesting.

We’re going to have time for Q&A in a few minutes, so get your questions ready. We’ll have time for three or four questions.

You and I, a few months ago when we did the interview for Decoder, we talked a lot about AI and this kind of analogy to... I don’t know if people have seen the
last season of Westworld. The main character has this job where she just goes in and talks to a computer and creates virtual worlds as a narrator. And you said
you see that happening on Roblox in the not-too-distant future. You all talked a little bit more about this at RDC a couple of weeks ago.
</item 30>

<item 31>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
Since they’re meant for both experienced gamers and children who might be new to the franchise, they often locked more challenging levels behind the story’s
completion. This meant the beginning of the game could be a slog as you rushed through easier levels to get to the more challenging bits. But with the addition
of difficulty ratings and hidden paths that lead to 5-star levels long before you finish the game, there isn’t the same rush to get to the “good stuff.” And I
should say that 4- and particularly 5-star levels are balanced just right. Completing one feels like a rewarding challenge, without crossing over into
punishing.

I do have some very minor complaints about things like mummy enemies (pulling their wraps feels a bit tedious) and I fear the Elephant Suit might be a bit
overpowered in comparison to the Drill Hat. The 5-star levels and rhythm stages are also so good I wish there were more of them, I just can’t get enough.
</item 31>

<item 32>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For me, it’s more a necessity than anything else. So it’s not often that a piece of media — or anything, really — leaves me with the feeling that I need to make
something, to spend time in the kitchen reveling in the tedium of chopping and the sizzle of onions frying.

Venba elicited that urge, reminding me that food is not just something to keep me alive, but something to be cherished. Venba is a cooking game that focuses on
an immigrant family that’s moved from India to Canada. Food transcends the story by way of simple cooking minigames as I move through the chapters of main
character Venba’s life — moments that switch between painful and heartwarming. Venba packs as much heart in its one-hour playtime as games 30 times its size.
—N. Carpenter

Related Venba expands the boundaries of the cooking genre

Top 25

25.
</item 32>

<item 33>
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
</item 33>

<item 34>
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
</item 34>

<item 35>
Castlevania: Nocturne is a revolutionary epic that does the franchise’s best games justice (The Verge, 2023-09-28T20:06:12+00:00)
But in all the bloodshed, Nocturne still finds the time to make its characters (and by extension, you) think about what it means to slaughter technically
innocent people for a genuinely noble cause. That beat isn’t entirely original, and Nocturne’s mindful about leaning on it too hard as it begins to weave
Annette and Edouard’s stories together with Richter and Maria’s in France. Still, it creates a resonance between the show’s action and the concepts it’s
tackling that makes the season as a whole work beautifully.

Image: Netflix

Occasionally, there are moments where the fluid dreaminess of Nocturne’s overall art direction butts up against the show’s application of 3D animation to make
certain pivotal moments pop. It can be jarring when traditionally animated characters who were just popping in and out of view using tricks of the eye suddenly
turn to the camera with deeper faces accented by flat shadows that weren’t there a second before.
</item 35>

<item 36>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The Quiet Year

Em Friedman, associate professor of English at Auburn University and Polygon contributor

Look, The Quiet Year appeared not once but twice on last year’s roundup, I know. Jay Dragon praised its elegance and Keerthi Sridharan noted the way their game
group used it as a prologue (as Friends at the Table and The Adventure Zone have popularized), and it’s a standard early on in my TTPRG class. But for me it was
the standout game of this year because after running it for my niece (then 4) and nephew (8), my nephew asked that I run “the skulls game” for his entire class.
While not intended for a dozen grade schoolers, it turns out the mechanics of The Quiet Year — which ensure everyone gets to have their turn unimpeded by the
commentary of others, ritualizes dissent and discussion, as well as having a glorious sheet of blank paper to draw the zombie chicken monster friend of your
dreams — turned out to be a perfect framework to imagine how to work together.
</item 36>

<item 37>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
Passan wrote a piece about 10 teams to watch the rest of the offseason, and he threw this little note in the section about the Red Sox, and how they needed to
sign Yoshinobu Yamamoto.

Boston's bats are good, or good enough at least, to avoid having to spend like mad in a down year for free agent hitters -- unless, of course, it's for Ohtani,
who has an affinity for Boston. If the Red Sox don't hit that jackpot, they're backfilled nicely with a system that includes outfielder Roman Anthony, shortstop
Marcelo Mayer and catcher Kyle Teel, among the best trios of offensive prospects in baseball.

It's cool when the best player in the world is a free agent and has an "affinity" for your town.

'Money's great, but winning's better'

Date: Nov.
</item 37>

<item 38>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
That informs the offseason trade landscape, which is headlined by a few stars deep into their arbitration windows. Without many clear rebuilders, it’s possible
we see more swaps of big leaguers at positions of need between teams that expect to compete.

Before we get to the list, a note on methodology. This isn’t a strict ranking of players’ trade value, nor is it solely about likelihood of being moved. We’re
trying to balance both of those things, an inherently subjective exercise.

All projected salaries for arbitration-eligible players are courtesy of MLBTR contributor Matt Swartz.

1. Juan Soto, LF, Padres

Other than Shohei Ohtani’s free agency, there may be no bigger story of the offseason than Soto’s future in San Diego. He is entering his final year of club
control, projected for a $33M salary that would be the highest ever for an arbitration-eligible player.

The Padres are scaling back payroll, perhaps as much as $50M.
</item 38>

<item 39>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
After the game, Mintz wrote a well-reported story on how the Braves pulled off the improbable comeback, coming back from down four runs at one point, to win the
game, and deep in the article, wrote the following:

Kevin Pillar's young son, sporting a custom "Money Mike" headband, waddled over to his favorite center fielder for a fist bump. Third-string catcher Chadwick
Tromp strutted by Harris' locker offering a congratulatory "Mike is him!" All while Braves shortstop Orlando Arcia cackled emphatically about Harper's
misfortune, bellowing "ha-ha, atta-boy, Harper!" repeatedly as reporters circled the room.

As Mintz pointed out, he was not the only one to allude to the celebration from Arcia. The Washington Post's Chelsea Janes also wrote about it, saying that one
of Harris' teammates was yelling, "Atta boy Harper."
</item 39>

<item 40>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
While the playing habits of a Twitch streamer don’t represent the average player by any means, content creators certainly shape public opinion about games.

“Negative sentiment is very profitable,” says the AAA game developer, who noted that social media platforms are built to highlight popular — and sometimes
caustic — content. This dynamic sets up an inherent tension between game developers and hardcore players like Twitch streamers, who are not the main audience of
most games but are often some of the most visible players.

“I don’t at all think that streamers are embodying some typical player behaviors, like ‘Brandon,’” the developer continues, posing a name for an imaginary
everyday consumer. “There’s definitely a model of consumers nowadays who probably parrot those sentiments. They did not arrive at those conclusions themselves.”

“There is inherently [a] vicious and negative cycle for everyone involved, for how live service interacts with Twitch as a medium”

The misinformation will vary, but Twitch both shapes that discourse while also becoming the very metric that people use to make sense of a game’s situation.
</item 40>

<item 41>
Unraveling Potential Reasons Why the Dodgers May Not Pursue Shohei Ohtani and Mike Trout in Free Agency Despite Their Availability (Essentially Sports,
2023-11-18T21:21:03+00:00)
The Los Angeles Angels have gone through a tough year. After a heartbreaking 2023 season, they now have to cope with the impending exit of their star two-way
star, Shohei Ohtani. The team is also open to trading their nine-time Silver Slugger hitter Mike Trout, should he request it. In a huge miss, a team that
couldn’t do well even with two of the league’s biggest talents on their roster may lose said stars at the same time. Will they choose to stay in LA?

America’s Favorite Video Today

The Halos’ cross-town rivals, the Los Angeles Dodgers, have been eyeing the dynamic Troutani duo for a long time. However, despite fans’ expectations, the
Dodgers’ Ohtani-Trout conquest might not take place—and for good reasons.

Do the Dodgers have the budget to afford Ohtani and Trout on the same roster?
</item 41>

<item 42>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
Those in Philly would like to forget the Astros’ combined no-hitter in Game 4 of last season’s World Series, so instead we’ll concentrate on Roy Halladay’s 2010
no-hitter in Game 1 of the NLDS against the Reds. In his first postseason start, Halladay allowed only one baserunner, when Jay Bruce walked with two outs in
the fifth inning.

Our take: Look, Philadelphia fans have thrown snowballs at Santa Claus and batteries at J.D. Drew. Their Phanatic mascot is iconic, but part of his charm is the
way he – it? – taunts and antagonizes opponents. It’s a real love-it or hate-it place to play. The Phillies and their fans are capable of producing
unforgettable moments, like Wednesday night when Bryson Stott hit a grand slam and the ballpark provided the only commentary necessary.
</item 42>

<item 43>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 43>

<item 44>
A field guide to the vampire authors who were probably vampires (Polygon, 2023-11-09T17:12:20+00:00)
Where Anne Rice made vampires sexy but still took pains to remind readers that they were fundamentally the stuff of nightmares, Hamilton’s Anita Blake series is
more like the merrily obscene aesthetic of a 1970s grindhouse flick. Her characters bash, slaughter, and jump one another’s bones (animated or otherwise), but
it’s all in good fun. With her books, the sexy and violent vampire has reached a Looney Tunes stage of madcap romp, and audiences can’t get enough of it.

But does that make Hamilton herself a vampire? I’d argue to the contrary. Nothing serves the vampire cause less than undermining the air of looming menace that
they’ve been cultivating since the 15th century. Vlad the Impaler worked for that nickname, dammit, and the last thing they need is for an airport novel to make
a stake through the heart look fun. No, Laurell K. Hamilton isn’t among the denizens of the undead. She’s the one thing they’ve come to fear this millennium: a
good punchline.
</item 44>

<item 45>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It’s very rare for a Soulslike to ever feel like anything more than a knockoff — even when they’re decent fun, like The Surge. But the best compliment I can
give Lies of P is that it feels like the genuine article, a FromSoftware game developed in an alternate dimension and somehow released in this one by mistake.
But it wasn’t a mistake or luck that made Lies of P, and it wasn’t FromSoftware, either; it was a talented group of developers at Neowiz Games and Round8 Studio
that took a tired genre, paired it with a bizarre IP, and knocked it out of the park. —Ryan Gilliam

Related Lies of P carves a singular space out of the Soulsborne genre

48. Tchia

Developer: Awaceb

Where to play: PlayStation 4, PlayStation 5, and Windows PC

Tchia is an open-world adventure game set in a fictional version of island nation New Caledonia — inspired by Awaceb’s co-founder’s childhood in the country.
</item 45>

<item 46>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And if you just enjoy a good yarn and have access to basically any screen and $15, then you’re a perfect mark too. It runs as well on console and PC as it does
on iOS and Android, so don’t fret about where you play, just do so and soon! Before Square Enix stops investing in all these oddities. —Chris Plante

22. Marvel’s Midnight Suns

Developer: Firaxis Games

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

[Ed. note: Marvel’s Midnight Suns was released in 2022, but it just barely missed the cutoff for our best video games of 2022 list, so it’s eligible for our
2023 awards.]

I know what you’re thinking: Another licensed Marvel game? Come on, right? But hear me out. I played Marvel’s Avengers, too, and this isn’t that.
</item 46>

<item 47>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
The Max Fried-Jorge Soler game in 2021 happened in Houston. The iconic moment at Truist Park could be Eddie Rosario’s dazzling catch at the wall in Game 4 of
the 2021 World Series, but the most memorable — even though it didn’t lead to a championship — might be rookie Ronald Acuna Jr. hitting a grand slam off Walker
Buhler in Game 3 of the 2018 NLDS, which happened to be the first postseason game ever played at the ballpark.

Our take: Obviously, there are issues bigger than baseball to deal with here. The war chant and Tomahawk Chop are offensive and problematic, but we’re not going
to resolve that issue in the next four weeks. In fact, it’s all about to come front and center — again — as the best team in baseball opens its postseason with
a roster that would be plenty intimidating in a Little League park with metal bleachers.
</item 47>

<item 48>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
The reward isn’t XP or limited-edition outfits. It’s the play itself.

Don’t mistake the creative abundance (and refusal to wear out one’s welcome) for a short game. Levels are everywhere. Wonder’s map features six worlds, but
levels can also be found in the hub area, along with... to avoid spoilers, let’s just say elsewhere. The familiar rhythms of a Mario game have been broken, with
bosses appearing without warning, some worlds ending with no boss fight at all, and the occasional surprise stage that materializes like a mirage.

Whether or not Super Mario Bros. Wonder is the unofficial Super Mario Bros. 5 that dorks like me have long wanted, I’ll leave to the forums. But I will say
this: What a joy it is to play a Mario game and not already know how to read it, to not have my muscle memory do more work than my brain.

With rumors that the Nintendo Switch’s successor could arrive early next year, I would be fine if Wonder were this console’s last big release.
</item 48>

<item 49>
Shohei Ohtani rumors tracker: Latest news, updates on free agent's MLB future (Sporting News, 2023-11-27T21:20:11+00:00)
Interesting, certainly.

Mariners out of the Ohtani chase?

Date: Nov. 17

Source: Daniel Kramer, MLB.com

Here’s the key piece of the article: “Industry sources told MLB.com this week that landing Ohtani doesn’t appear to be within the Mariners’ realistic agenda
this offseason.”

In a way, that’s surprising. The Mariners seem to check a lot of boxes for Ohtani. They’re set up to win for a long time with a bunch of young starting pitchers
and a co-superstar in Julio Rodriguez. Plus, Ohtani would get to be part of the quest for the franchise’s first World Series title, he’d get to wear the same
uniform as his baseball hero, Ichiro, and he’s lived there in the offseason. So it must be about the money, and Seattle’s reluctance to even get in the
conversation. That’s gotta be super disappointing for Mariners fans starved for a title, right?
</item 49>

<item 50>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
One of the Miles-specific side quests involves learning about the artistic history of Harlem, and it entwines the real-life histories of Josephine Baker,
Langston Hughes, and Charlie Parker with the fictional history of SHIELD and other Marvel properties. An early mission shows off Insomniac’s technical chops
with a section that cleverly borrows a trick from Ratchet & Clank: Rift Apart. Of the two Spider-Mans, it’s Miles who feels more alive with the possibility to
break free of expectation and canon.

[Ed. note: Spoilers follow for Spider-Man: Across the Spider-Verse.]

The recent Spider-Man: Across the Spider-Verse has an obsession with “canon events,” pivotal moments in a Spider-Man’s life that the film’s villain, Spider-Man
2099, is dedicated to maintaining across the multiverse.
</item 50>

<item 51>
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
</item 51>

<item 52>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
(If you can get past the Frankenstein-ification of the boroughs, that is. RIP Chelsea.)

There are hints of greater thematic aspirations within Spider-Man 2. Questions about mass incarceration, recidivism, and reintegration into society for formerly
incarcerated people; worries about the surveillance state and what we give up when we engage with modern technology. These things appear, however fleetingly, in
Spider-Man 2, but there isn’t enough time to elaborate on any single one in the unrelenting march of set-piece after glorious set-piece.

But I’m glad they’re there, anyway. Because if we’re going to retell a story, we ought to retell it anew. Canons were made to be broken, and Spider-Man 2 swings
in that direction. With a sequel teed up by the game’s final act, I’m eager to see where Insomniac goes with that momentum. Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct.
</item 52>

<item 53>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Illustration by Sarah Oh / The Verge Read next: Pokémon Sleep helped me catch ’em all — all the z’s, that is

Much of the opening episode of the series plays out as a nostalgic parallel between the trials of working life and the journey to become a Pokémon Master. The
childhood friend who works for another company is your rival. The product presentation to an investment CEO with the company’s status on the line is a gym
battle.

She rediscovers Pokémon in a box of items sent from her mother and begins to replay this formative adventure; there are clips of the game or shots where we see
the joy on the faces of both child and adult Madoka from the dim glow of the Game Boy screen. Pokémon love even intertwines with the music scoring the series: a
relaxing bar plays a slow jazz-infused rendition of the Pokémon Center theme, just like how a synth rendition of Pallet Town marks the start of Madoka’s
journey.
</item 53>

<item 54>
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
</item 54>

<item 55>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
You don’t get the full gale force of this film, its pleasures and its overarching point, without Scorsese reaching back to his past work, and relying on viewers
to recognize his voice in the storytelling.

Killers of the Flower Moon

Killers of the Flower Moon is perhaps most closely related to The Aviator as a film that appears to be a recognizable, industry-friendly form of awards-season
prestige. It’s also a return to Scorsese’s core themes and characters. It’s another cast of avarice-fueled, violent white American dumbasses gaining ill-gotten
wealth and making the country incrementally worse. It’s again about those men failing up, consolidating power, and shading the country more evil.

Killers adapts a major literary work of historical true crime from a New Yorker writer. The book delves into an obscure but monstrous historical incident that
is a cosmic truth in miniature, an evil that speaks to the heart of the entire dark American project.
</item 55>

<item 56>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
This year, we have the Avengers of rhythm games, Theatrhythm Final Bar Line, and Paranormasight: The Seven Mysteries of Honjo, an excellent riff on the visual
novel penned by a beloved storyteller — whose best series has never appeared in the U.S.

What should you know about Paranormasight before you play? Well, ideally nothing. Why else would I be eating up my word count?

But if you insist: It’s a mystery — and a horror mystery at that. You travel to 1980s Japan, specifically the Tokyo neighborhood of Honjo, located not so far
from the modern Tokyo Skytree. It’s hard to imagine that modern landmark ever towering alongside these streets, which are filled with shadows and lethal curses.

If you have even a passing interest in urban legends, spooky folklore, cults, and deadly rituals, or you’ve enjoyed series like Zero Escape and Danganronpa,
Paranormasight is an easy recommendation.
</item 56>

<item 57>
Shohei Ohtani rumors tracker: Latest news, updates on Dodgers, Cubs & more as free agency short list emerges (Sporting News, 2023-12-01T22:05:46+00:00)
4

Source: Ken Rosenthal, The Athletic

While one report earlier Monday indicated Ohtani isn't expected to sign before the end of the Winter Meetings, the process seems to be moving along.

The Athletic's Ken Rosenthal reports Ohtani is "believed" to have met with the Blue Jays at the team's complex in Florida on Monday, far away from the meetings
in Nashville. The Blue Jays have been pursuing Ohtani and Juan Soto in hopes of striking a deal for one of the two stars.

Braves are reportedly 'engaged' with Ohtani's camp

Date: Dec. 4

Source: Jon Morosi, MLB Network

It's not surprising that any and all teams should be interested in Ohtani's services, but imagine the Braves landing the superstar? According to MLB Network's
Jon Morosi, the Braves are "engaged" in talks with Ohtani's camp.
</item 57>

<item 58>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Within all that were families, often two or three generations, sharing in a mutual love of Pokémon.

The results speak for themselves. In recent years The Pokémon Company has recorded record profits and revenue, while the games, anime, and TCG are more popular
than ever, with both new mainline Switch entries selling over 20 million copies. The phenomenon of growing out of Pokémon is no longer a concern. Even if young
kids stop playing the video games as they grow, that doesn’t mean they won’t still engage with this world via other means. Nor does it mean they won’t introduce
their own children to the series in the future.

PokéTsume is a series that’s only possible because of a reinvention of what Pokémon can be. While, in reality, it’s a mostly light, inoffensive promotional tool
to sell games (it’s no coincidence the second episode has a scene of a young kid playing the latest entries in the series on his Nintendo Switch), it represents
everything the franchise has aimed to be in recent years.
</item 58>

<item 59>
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
</item 59>

<item 60>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
It’s a mechanic that feels inspired by recent roguelikes, such as Hades, and it does a great job of adding customizability and replayability.

Have you ever thought about what it would be like to hear Piranha Plants serenade you? Screenshot by Sam Rutherford/Engadget

However, the biggest twist in the game is the Wonder Flowers themselves. In addition to the one Bowser stole, there’s also one hidden in almost every stage. And
if you find it, you better be prepared for the unexpected. Touching them transports you to an alternate dimension where the rules of the Marioverse have been
completely rewritten. In one level Super Stars rain down from the sky, while in another you might be transformed into a giant slime. You may also run into
Wonder Flowers which converts the game from a side scroller into a top-down 2D maze or suddenly find yourself the target in a shooting gallery.

Almost every flower is different and the possibilities are seemingly endless.
</item 60>

<item 61>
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
</item 61>

<item 62>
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
</item 62>

<item 63>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
Mario has been stomping Goombas, smashing blocks and running from left to right for damn near 40 years. How is Nintendo supposed to keep its classic side
scroller feeling fresh after all this time? First, you shift the location to a brand new kingdom. Next, you introduce a bunch of new enemies and power-ups. But
what really pushes things over the top is the introduction of a new mechanic that turns everything you think you know about Mario games on its head. What you
get is Super Mario Bros. Wonder, a game that dazzles and delights while living up to its name in a variety of ways.

Warning: This review includes some light spoilers, including the number of worlds and descriptions of some hidden levels.

The game starts simply enough with Mario and crew (Luigi, Peach, Toad, Yoshi, Nabbit and, for the first time, Daisy) visiting Prince Florian of the Flower
Kingdom.
</item 63>

<item 64>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
All of which is why I find Tears of The Kingdom so damning — it denies such space for imagination. Its narrative is ultimately not just a perpetuation of
Hyrule’s status quo, but it introduces new constraints that deny queer subtext and even expression where once there was room before. And we can tease out these
changes by going back to the fulcrum of gender discourse in Breath of the Wild: Gerudo Town.

Gerudo Town is a gendered and raced space unlike the other settlements on the periphery of Hyrule. Alongside the bird people, fish people, and rock people, the
Gerudo are a vaguely Arabic or North African-coded, all female, matriarchal society. Their culture is a site of friction and humor in both games. The Gerudo are
at once obsessed with and scornful of men, found on pilgrimages to find their one true love, a monogamous myth perpetuated by their own teachings, or else
behind the walls of their single-gender desert city.
</item 64>

<item 65>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
"That's taking away from true reporters and true journalists. Where were you on the random Tuesday in April in Cincinnati when this team was playing in
Cincinnati? Where were you on a rain delay, and you have to sit in the press box for all of this time? It's ridiculous."

"And then some jackoff comes in at the end of the season that gets a credential, God only knows why. And the clubhouse is a sacred space." Alanna Rizzo went off
on Jake Mintz's clubhouse reporting on MLBN's "High Heat" Thursday. pic.twitter.com/6dooqeLPnh — Awful Announcing (@awfulannouncing) October 12, 2023

Rizzo's comments immediately drew heat from the baseball journalism world, including from Janes, who posted a thread defending Mintz. Janes reported that
cameras and recorders were recording, and that Arcia yelled the comments while they were recording and with more than a dozen reporters around.
</item 65>

<item 66>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The idea is that, since you’re never that far from flat ground, completing your route is more a game of mind over matter. You don’t “finish” a problem. You
“solve” it. Like a puzzle.

When it comes to rock climbing, Jusant just gets it in a way few other games — if any — have.

To be clear, Don’t Nod’s Jusant isn’t technically about bouldering. (A climbing game where you’re never more than 12 feet off the ground would have precisely
zero stakes.) But it’s an apt conduit for the spirit of bouldering, in that every route you traverse is a problem to solve. By alternating triggers to dictate
which hand goes on which handhold, you navigate these problems. Environmental hazards and a pesky stamina wheel make things progressively trickier. You’re
always clear on your heading. (It’s up.) Figuring out how to get there is another matter.
</item 66>

<item 67>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
More than 25 years since the original game’s release, multiple generations of kids have become adults under the watchful eyes of Pikachu and friends, and the
series has grown to encompass everything from anime and merchandise to card games and Hollywood blockbusters. Perhaps most surprisingly of all, with the growth
in popularity of trading card games like Pokémon in a postpandemic world and the record-breaking sales of the recent generation of titles despite quality
concerns, it only seems to get more popular by the year.

For a franchise to retain relevance for as long as Pokémon, it must evolve — and not just evolve but interweave its ideals into the fabric of daily life. Those
early generations of kids need to pass on their love of Pokémon like how Disney animated classics often serve as a formative childhood introduction to film.

Perhaps nothing encapsulates Pokémon’s successful transformation from video game to a way of life quite like PokéTsume.

PokéTsume. Image: TV Tokyo

But what even is PokéTsume?
</item 67>

<item 68>
Rogue Trader’s role-playing embraces the brutality and freedom of Warhammer 40K (Polygon, 2023-12-06T13:00:00+00:00)
I love the characters, the environments, the writing, the lore, and the flow of battles. But I have concerns with the game’s pacing. By the end of the first
chapter, I had leveled up 16 times. Each level offered marginal rewards, like being able to move slightly farther during the character’s turn in combat or
having a higher parry chance when being attacked. A slow drip-feed system means each level feels less important, and even though I’m growing stronger, I don’t
get that sense of long-term satisfaction.

It’s especially frustrating to hit a roadblock like the one at the end of Act 1, where an incredibly tough boss rolls out of nowhere and spanks my crew — and I
can’t leave to go grind experience somewhere else. I eventually found out a way to cheese the fight by focusing on my melee fighters’ positioning, but it took
far too long banging my head against the wall. The victory tasted like ash in my mouth after all that frustration.
</item 68>

<item 69>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The best games this year told their stories in interesting ways, be it ignoring your superpowers to bike through your old neighborhood in Queens, a musical
number, or fractured memories hidden in a puddle. But Baldur’s Gate 3 takes experimental storytelling to another level. Every choice and every new direction is
a simple success, fail, or crit away. One roll of the dice after another can take you all the way from a crashed Nautiloid to the city of Baldur’s Gate itself.

In a year filled with beautiful stories and powerful moments, it’s the spinning whir of Baldur’s Gate 3’s d20 that defined video game storytelling in 2023. —RG

1. The Legend of Zelda: Tears of the Kingdom

Developer: Nintendo EPD

Where to play: Nintendo Switch

Princess Zelda is missing. Ganondorf has returned, somehow, and he’s really hot. So an age-old hero in a green tunic has to step in.
</item 69>

<item 70>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
Almost every flower is different and the possibilities are seemingly endless. In a recent volume of Nintendo’s Ask the Developer, I learned that the team had a
wall of sticky notes with over 2,000 ideas, and after playing Wonder, I believe it. Wonder Flowers feel like they add an extra half a level to every stage;
they’re a delicious dessert on top of an already bountiful meal.

Toad ain't scared of some stormy skies. Screenshot by Sam Rutherford/Engadget

Even without the aid of a Wonder Flower, the sheer variety of level types is impressive. Alongside classic stages that are capped off by grabbing a flag, there
are also races, badge challenges, puzzle levels and more. There are KO Arenas that let you pick your power-up of choice (Fire Flower, Elephant Suit, Bubble
Mushroom or the Drill Hat) before taking down waves of enemies, while Break Time levels provide quick 30-second bursts of excitement. You’ll never be bored,
even if you want a change from standard platform jumping.
</item 70>

<item 71>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
Advertisement

But have you ever seen them play in front of 40,000 screaming fans when the stadium lights go dark and the entire ballpark starts doing the Chop in unison with
their lit cell phones?

“It does add something to the offensive ambiance,” our Braves scribe David O’Brien noted.

Truist Park had 54 sellouts this season, and the place drew just over 3.19 million, which was the Braves’ highest total attendance since the park formerly known
as SunTrust opened in 2017.

The Braves have won six straight division titles, and they’ve been to the playoffs 22 times since 1991. This is not uncharted territory for them. This ballpark
is going to be packed with fans who know their team is good and will not be quiet about it, regardless of what anyone else thinks.

No. 3: Baltimore Orioles Team Venue Opened Capacity Att.
</item 71>

<item 72>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Desperation

Tim Hutchings, game designer and academic

The best game I’ve played this year is a tie between Desperation by Jason Morningstar and Orestes’ Choice by Susanne Vejdemo. Desperation is a card-driven TTRPG
with a marvelous mechanic: Players draw a card with a bit of spoken text on it and then assign those words to one of the characters in play. It is so dang smart
and makes for rich yet tight storytelling as the cards force new contexts for the actions of the characters.

The game comes with two dark American Gothic-flavored scenarios: a starving Kansas town locked in a brutal winter and a cursed fishing boat lost in the north
Pacific. The faux woodcuts by Jabari Weathers and Brennen Reece are wonderful to look upon and convey the game’s tone as much as the flavorful card text.

My best game experience was Orestes’ Choice, a LARP by Susanne Vejdemo.
</item 72>

<item 73>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In a blog post ahead of today’s hearing — which deploys a crisis-PR-esque headline claim of “setting the record straight” — she criticized the article as “a
series of insinuations looking for a home”; claiming it paired an outline of “a selection of meetings I had, of events I attended, or conferences I addressed”
with “a conspiratorial tone” in an attempt “to create the impression of financial influence where there is none”.

Fotiadis was asked by the LIBE committee about the accusation that the journalists had, essentially, been spreading disinformation — and specifically whether he
believed Johansson and the Commission’s response to it amounted to a restriction on media freedom. He responded by saying he did not think that was the case.
But went on to express surprise at how the Commission had reacted to the scrutiny — to its instinct to deploy “spin-doctor” tactics to try to discredit the
article, rather than engaging with the substance of the concerns being raised.
</item 73>

<item 74>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Image: TV Tokyo

But what even is PokéTsume? Prior to the premiere of the series in Japan last month, there had only been one prior attempt at live-action storytelling within
the world of Pokémon: 2019’s Detective Pikachu. Unlike Ryan Reynolds’ wisecracking gumshoe Pikachu, PokéTsume was the first Japanese live-action foray into
Pokémon and doesn’t even take place within the universe of the games.

In this series, we follow Madoka Akagi, portrayed by popular Japanese idol Nanase Nishino of Nogizaka46, a recent graduate moving out of her childhood home to
live in the city and follow her dream of becoming a creator with an upstart company called ADventure. She played Pokémon Red and Blue (Red and Green in Japan)
when she was a kid but has long since grown distant from the franchise.
</item 74>

<item 75>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
You play as a broody Clive Rosfield, a young man whose life’s work is to protect his little brother, Joshua. The story begins when Clive’s life takes a turn for
the worse and he vows to destroy the monster who ruined his and his family’s legacy.

Developed by Creative Business Unit III, Square Enix’s internal team behind the MMORPG Final Fantasy 14, 16 leans into patchwork territories of fantasy genre
fare. There is palace intrigue, a whole lot of sex, and endless war between nations. But the developers then sprinkle in Final Fantasy elements like mother
crystals, dazzling kaiju fights between summons (known as Eikons in this iteration), and of course, Chocobos.

The quality of the story in this long and linear character-driven RPG waxes and wanes, but the action combat is among the best I’ve ever played. The gameplay
grips you from the very beginning as Clive smoothly dashes, parries, and swings his giant sword and varied magic with a dazzling amount of style.
</item 75>

<item 76>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
Many players have celebrated The Legend of Zelda: Breath of the Wild for the space it made to find queer expression in Hyrule. Its story provided just enough
possibility space for players to explore in ways that did not conform to its developers’ intent. But stepping into Hyrule Field again in Tears of the Kingdom, I
felt much more constrained.

Players have been looking for gender in this generation’s iteration of Link since before Breath of the Wild released. Donning his tunic’s now iconic champion
blue, Link’s androgyny in the game’s very first teaser trailer back in 2014 stirred mainstream audiences to scrutinize the player character’s presumed gender.
And as early as that had come into question, so too did the character’s entire identity. The idea of a female Hero of Time simmered. And if the character shown
wasn’t Link, then maybe it was a playable Zelda.
</item 76>

<item 77>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
So, yes, the ballpark is packed tighter than toes in a cowboy boot, and the place gets louder than a Pantera concert in a concrete basement, but these Astros
just haven’t responded to it. Why not? Should a visiting team really be all that intimidated by it? Bring back the in-play flagpole atop Tal’s Hill, we say!

No. 4: Atlanta Braves Team Venue Opened Capacity Att. (2023) Braves Truist Park 2017 41,084 39,401

Memorable postseason moment: When the Braves won the World Series in 1914, they were still playing in Boston. In 1957, Milwaukee. When Sid Bream slid home to
beat the Pirates in 1992, the Braves were in the right city but at the wrong ballpark (Fulton County Stadium doesn’t count). The Max Fried-Jorge Soler game in
2021 happened in Houston.
</item 77>

<item 78>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Sun’s Hatbox is about a hat delivery person (or maybe it’s just a blob with legs?) that takes their job way too seriously. At the beginning of the game, a
customer’s package gets stolen and whisked away to a nearby towering castle. Despite the client’s apathy toward a single missing hat, the delivery company,
named Amazin, proceeds to set up an entire subterranean paramilitary operation beneath the poor customer’s home.

As its premise suggests, this pixelated 2D roguelite leans into the absurd. Part Metal Gear Solid 5, part Spelunky, you undertake missions where you blast away
enemies and kidnap them for your own operation, all while slapstick action unfolds. While on a mission, anything from a desk lamp to daggers is fair game for a
weapon. In between fights, you expand your base, where you manage a staff of brainwashed blob-people. It’s fast, frenetic fun, and especially enjoyable to share
with friends in co-op. —Ana Diaz

49.
</item 78>

<item 79>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
As far as games go, there are probably very few out there that require such a strict fidelity to the road laid out before you, but City of Winter uses this
structure to facilitate the kind of deeply resonant character arcs and development that many role-players crave in their games. An astoundingly complex game,
bringing your best stories to the table will leave you with a sense of loss and belonging that seem to walk together, hand in hand.

Dead After Dinner

Jason Morningstar, owner, creative director, and lead designer at Bully Pulpit Games

Jenn Martin’s game Dead After Dinner combines the relentless procedural revelation of For the Queen with Knives Out-style murder mystery, and it is endlessly
hilarious. Everyone is part of a miserable family stuffed with resentment, somebody is getting killed, there will be uncomfortable questions, and a murderer
will definitely be revealed. Or will they? Dead After Dinner is a truly pick-up-and-play murder mystery that will delight you and your scenery-chewing friends.
</item 79>

<item 80>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
This is a story, broken into pieces, we learn. One that ended badly before. One that will likely end badly again. Will you still put it together?

Alan Wake 2 is full of words but few are in order. It is set in places of confused geography, full of people who don’t quite belong, in rooms that might be
different each time you enter them. Alan Wake 2 is wrong, and you must make it right, if you can.

Remedy Entertainment’s assured masterpiece is less about stories and more about dreams — the way they can slip from frightening to absurd at a moment’s notice,
about how we can get lost in them, learning from our experiences or succumbing to insecurities. How video games can mimic their shape, or lack thereof.

It is about repetition, and the way we find meaning in stories and people and places by returning to them over and over, wondering if we changed or they did.
</item 80>

<item 81>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
Galactic travel! 2D Mario, conversely, defaulted to a vessel for nostalgia.

I can say with confidence that Wonder shares those early games’ inventiveness, and their disregard for what should and shouldn’t be in a Mario game. When
playing Wonder, I’ve imagined how it came to be: In my fantasy, since the ’90s, every time a Nintendo developer had an idea that “didn’t fit the tone” or
“wasn’t Mario enough,” they wrote it into a notebook. And eventually, with no space left, someone had the gall to say, “Let’s turn this stuffed notebook of
chaos into a game. Because why shouldn’t Mario be an elephant? Why shouldn’t Wigglers wear roller skates? And why shouldn’t Luigi skydive?”

Wonder’s creators have so many new ideas to share that their creativity is unapologetically wasteful, which I say as a compliment. Many gimmicks in Super Mario
Bros.
</item 81>

<item 82>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Gruff game show watchers who claim the puzzle is just a clone of BBC’s long-running Only Connect miss the personality within; Connections writer Wyna Liu brings
a tremendous wit to each day’s puzzle, constructing thematic grids and throwing synonym curveballs. And like with Wordle, there’s a sense of accomplishment when
you land all four sets — there’s no better start to a day than gloating to friends and family about how you completely nailed Connections. —Matt Patches

30. Hi-Fi Rush

Developer: Tango Gameworks

Where to play: Windows PC and Xbox Series X

In Hi-Fi Rush, you play as Chai, a guy who must escape the factory of a villainous corporation. In a workplace accident, Chai’s iPod gets punched into his
chest, making him sensitive to sound and staying on beat. What follows is a joyful action-rhythm game where you explore, climb, and fight to the beat of the
music.

The game is a remarkably inviting take on a genre not exactly known for being accessible.
</item 82>

<item 83>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—M. Mahardy

17. Dredge

Developer: Black Salt Games

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

Dredge is a Lovecraftian horror experience masquerading as a simple fishing game.

The open ocean is filled with terrible creatures that can and will damage or destroy your boat. And each of the major islands you visit comes with its own evil
sea beasts that must be dealt with if you want to progress the story or fish peacefully. Dredge ultimately tells a dark parable about loss, and how obsession
can own you if you aren’t careful.

But what makes Dread so special — and one of the best games of 2023 — is that under its foreboding story and twisted environments is a fishing game that grows
more complex with every outing, centered around an upgrade system that feels amazing to progress through. As the dangers around you grow, so too does your
ship’s capabilities.
</item 83>

<item 84>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
But that would also be underselling the game, and understating things quite a lot.

Diving into the mysterious Blue Hole, Dave spends the first two quarters of his day swimming deeper into the colorful abyss, discovering both sea life and a
story that’s equally absurd and earnest. When you’re not picking up sea urchins or spearfishing sharks, Dave is assisting the rest of Dave the Diver’s cast of
characters — his sushi business partners, a community of seafolk, an anime-obsessed weapons expert, and a pair of dolphins. At night, Dave slings sushi and
pours drinks at the restaurant, frantically running back and forth between clearing dishes, delivering sushi, and refilling the freshly ground wasabi. Between
all that, Dave’s harvesting rice and vegetables on a farm, curating a hatchery, racing seahorses with mermaids, and taking down a suspicious group masquerading
as environmental activists. Somehow, there’s even a well-done rhythm video game — starring one of those anime idols that the arms dealer loves — that makes
perfect sense.
</item 84>

<item 85>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Billionaire entrepreneur Mark Cuban, who paid $1.8 million (approx.) in penalties on behalf of his team, the Dallas Mavericks, fondly remembered the former NBA
commissioner David Stern, on his death in January 2020. Stern came and instituted an anti-drug agreement and even banned All-Star player Michal Richardson for
life for drug abuse. The revitalized image of the NBA helped rake in the moolah from sponsors and made it more appealing to fans. He even went against the tide
to open up the Olympic basketball competition to NBA players resulting in the famous “Dream Team” of 1992. America has never failed to win a medal in the 19
Olympic basketball games that it has played since then.

ADVERTISEMENT Article continues below this ad

The NFL has had its fair share of, um, let’s say, “bumps” down the road as well.
</item 85>

<item 86>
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
</item 86>

<item 87>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
A normal person in a rural town has dreams of becoming a master. As they come of age and spring approaches, it’s time for them to begin their journey to chase
that dream. After saying goodbye to their mother and hometown, adventure awaits. They open the front door and take their first steps into a world full of new
experiences and things to uncover.

That’s right: it’s time to enter the workforce!

The Pokémon that existed when Game Freak and series creator Satoshi Tajiri kick-started a phenomenon in 1996, and the one that premiered its first live-action
TV series in Japan with Pack Your Pocket With Adventure (Pocket ni Bouken o Tsumekonde, or PokéTsume for short) last month, are almost unrecognizable. Which
makes sense when you go from creating a game in a home office to a franchise more lucrative than the Marvel Cinematic Universe, Harry Potter, and Nintendo’s own
Mario combined.
</item 87>

<item 88>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
And critically, Microsoft has a habit of making its big blockbuster games available to play on Game Pass, for a monthly fee, on the first day they release.

Image source, EPA-EFE Image caption, Bethesda, which is owned by Microsoft, launched its new game Starfield in 2023 - but only on Xbox and PC

It's up to gamers to decide for themselves whether it's a better deal to buy the game or pay to access it.

But it is worth noting this concerned the UK regulator so much it made sure Activision Blizzard games couldn't be streamed exclusively on Xbox for 15 years.

That might be because Microsoft has form here - when the hotly anticipated Starfield came out in September 2023 to critical acclaim, it was available
exclusively on PC and Xbox, and playable on Game Pass from day one.

If games are still on PlayStation, what's in it for Microsoft?

Even with games still able to appear on PlayStation, it's Microsoft who will be winning out.
</item 88>

<item 89>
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
</item 89>

<item 90>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Or, to give a more mass media example, like Star Wars: Visions, which gives creative leeway to a variety of animators and storytellers to play with the very
basics of what makes Star Wars Star Wars.

Spider-Man 2 doesn’t go quite this far, but where it does go is still satisfyingly slant. Wrinkles to critical characters and plot points will keep even
seasoned Spider-fans on their toes. Moreover, it plays like a dream, with smart additions to combat that enhance the power fantasy of being Spider-Man. Each
Spider-Man now has a full arsenal of special moves and gadgets that complement one another, making even the most basic combat encounter feel like a
choreographed ballet of kicks, thwips, and zaps. The game is beautifully rendered, taking full advantage of the newest PlayStation, with such detailed textures
on each unlockable suit that you’d swear they were real, and ray-traced window after ray-traced window in a loving rendition of New York.
</item 90>

<item 91>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
You play as Peppino Spaghetti, a chef who must race up the pizza tower in order to defeat the existential threat posed by Pizzaface, an enormous floating pizza
that also happens to be sentient. Super normal stuff. To get there, you platform through a series of levels, picking up speed as you zoom through enemies and
obstacles. It’s easy to get into a flow state.

Pizza Tower also beautifully captures the essence of the Wario Land series. The game is delightful to look at, with an irreverent art style that’s referential
to late-’90s and early-2000s cartoons, and absurd enemies and animations. Levels are also chock-full of secret rooms, passageways, and treasures, making it hard
to put down and fun to replay. —N. Clark

Related Pizza Tower is platformer paradise for Wario freaks

37.
</item 91>

<item 92>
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
</item 92>

<item 93>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Meanwhile Sophie, who was named Ubisoft's content creator of the year, told the BBC she "just wants the games to win".

"We want everyone to be able to play video games that they want to play, we want them to be accessible for everyone," she said.

"Obviously, we're going to have our opinions, but if the end result is good games, that's fine with us."

This Instagram post cannot be displayed in your browser. Please enable Javascript or try a different browser. View original content on Instagram The BBC is not
responsible for the content of external sites. Skip instagram post by cadaea Allow Instagram content? This article contains content provided by Instagram. We
ask for your permission before anything is loaded, as they may be using cookies and other technologies. You may want to read Meta’s Instagram cookie policy,
external and privacy policy, external before accepting. To view this content choose ‘accept and continue’. Accept and continue The BBC is not responsible for
the content of external sites.
</item 93>

<item 94>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I went into Tears of the Kingdom thinking I wouldn’t build much — I’d just follow the story and get through it; I left feeling like a genius engineer, building
all manner of bizarre contraptions (but mostly long bridges) to sail through skies and trundle over mountaintops.

I still catch my breath remembering that first time diving deep into the darkness of the Depths — the amazement I felt upon discovering a whole other world
underneath the one I knew, filled with skeleton horses and gloom-splattered Bokoblins.

And I remember when I realized where Princess Zelda really was… and then, many hours later, learning where she really was.

I never wanted to stop playing Tears of the Kingdom. I did stop, eventually — the year of 2023 in video games has spoiled us all with hearty meals and sweet
desserts — but I never stopped thinking about it. Every now and then, I picked my Switch back up to seek out another Lightroot, or solve another shrine’s
puzzle, until there were none left.
</item 94>

<item 95>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
One can even call her the third unofficial superhero in the latest PS5 exclusive.

A refreshing take on Mary Jane’s stealth missions makes her a strong character in Marvel’s Spider-Man 2

ADVERTISEMENT Article continues below this ad

In the first title, stepping into MJ’s shoes was a great concept, but the devs somehow couldn’t execute the plan flawlessly. As a result, missions featuring her
as a playable character were heavily criticized by most of the fans. There was nothing too special about those quests whatsoever.

Now, looking at Mary Jane in Marvel’s Spider-Man 2, there’s a very clear difference one can make out. In short, it feels comparing night and day. Being a
journalist at The Daily Bugle, her character is bound to go places in order to investigate mysteries. The first game had such situations, but the sequel
improved on them. It gives MJ a lot more strength instead of being someone who always needs to be rescued in the last moment. But how?
</item 95>

<item 96>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Every move you make could be your last one; all it takes to ruin a flawless run is a single ill-considered plan, just one seemingly minor slip-up. With the
abyss of failure forever yawning beneath 47, playing Hitman Freelancer can feel like tiptoeing along the top of a barbed-wire fence. The exultation of safely
making it to the final exfiltration point, having defeated a crime syndicate after completing a lengthy series of dangerous missions, is a high I’ll keep
chasing again and again. —Samit Sarkar

26. Venba

Developer: Visai Games

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

I don’t love to cook. For me, it’s more a necessity than anything else.
</item 96>

<item 97>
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
</item 97>

<item 98>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It is also the team’s magnum opus.

Set in a tropical world of zombie pirates, religious fanatics, and talking ships, The Cursed Crew sees you traveling freely across an archipelago as you revive
your undead crew, deploy them on dioramic worlds constituting some of the finest level design in video games to date, and dispatching enemies with a mixture of
tactical stealth and supernatural abilities. Taken at a distance, this mixture is undeniably niche. But seen up close, The Cursed Crew is as potent a creation
as we’ve seen since 2016’s Shadow Tactics: Blades of the Shogun or 2020’s Desperados 3, which respectively established and cemented the studio’s brilliant
design chops. I’ll miss Mimimi — but I can’t imagine a better farewell. —M. Mahardy

17.
</item 98>

<item 99>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
Sure, he’s a jerk, but he’s still kind of cool. It’s kind of hard not to be cool when you’re a vampire. That’s kind of the whole quandary with vampires as a
metaphor.

Adventure Time: Marceline the Vampire Queen

For 11 episodes, Adventure Time was a show with lots of weird shit, but no vampires. Then “Evicted!” introduced Marceline the Vampire Queen, and the show
changed forever. Marceline was key to what the show would go on to do so well: use its goofy sensibilities to tackle existentially dark and frightening things
quite seriously without losing its edge, and play with familiar tropes to create a fantasy like no other. Now with vampires!

Sesame Street: The Count

I don’t really know why there’s a vampire on Sesame Street. I love him, though.

Metal Gear Solid 2: Vamp

The Metal Gear Solid games are kings of the nonchalant narrative curveball.
</item 99>

<item 100>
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
</item 100>

<item 101>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
But then Bowser barges in and steals a Wonder Flower, which somehow allows him to merge with Prince Florian’s castle to create a floating mecha fortress of
doom. From there, your job is to collect Wonder Seeds (this game’s version of stars and shines) as you help the Florians restore order to their troubled land.

Screenshot by Sam Rutherford/Engadget

Right away, this has some subtle but important implications for the rest of the game. The first is that you immediately Wonder Flowers have wild and
unpredictable effects. The second is that, because you’re not simply recusing a princess trapped in a castle, the whole Flower Kingdom is working with you to
take down Bowser. Sometimes that means you might be rescuing some trapped miners. But other times the Florians are the ones helping Mario (who also has a new
voice actor for the first time) by rebuilding a bridge or donating a Wonder Seed at the beginning of a new world.
</item 101>

<item 102>
Castlevania: Nocturne is a revolutionary epic that does the franchise’s best games justice (The Verge, 2023-09-28T20:06:12+00:00)
But despite all of Julia’s skill with her family’s deadly heirloom, Castlevania: Nocturne’s world is one teeming with vampires even centuries after Dracula has
seemingly been destroyed, and the series opens at a devastating moment in Richter’s past that leaves him orphaned and unable to access his magic.

Though Nocturne takes place in the same continuity as the previous Castlevania show, it also uses major pieces of lore from Konami’s Castlevania: Rondo of Blood
and Symphony of the Night games to tell a riveting story about the inherent hypocrisies baked into the historic record of colonial nations embracing democratic
revolution.

Here, the French Revolution isn’t just a transformative period of social unrest between moneyed elites and impoverished peasants fed up with their subjugation.
</item 102>

<item 103>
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
</item 103>

<item 104>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
By Chad Jennings, C. Trent Rosecrans and Stephen J. Nesbitt

In one American League Wild Card Series, the whole thing turned on a play designed around crowd noise. It was too loud at Target Field, Twins shortstop Carlos
Correa realized, for the third-base coach to warn Blue Jays baserunners about a developing pickoff play. The Twins used the noise to their advantage, picked off
Vladimir Guerrero Jr. and secured a two-game sweep.

Advertisement

In the other AL Wild Card Series, empty seats were everywhere. The Rays are an excellent team that thrives on their underdog status — low payroll, injured
players, they always find a way — but playing in front of two of the smallest postseason crowds in the past 100 years, the Rays were swept by a Rangers team
that had nine fewer wins in the regular season. The indifference was deafening.

Home-field advantage, it turns out, just isn’t the same from one ballpark to the next.
</item 104>

<item 105>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
It is not as much of a heroic power fantasy as D&D 5e or Pathfinder, but neither is it as minimalist as many old-school games. With fickle gods, mutating
magics, lucky scoundrels, and ferocious fighters, DCC feels like playing through a Bal-Sagoth or Eternal Champion song. It’s also easy to pick up if your group
has any experience with D&D’s third edition or Pathfinder. DCC rocks! Its focus on simple, impactful rules was a core design inspiration for the (almost
system-neutral) Survivalist’s Guide to Spelunking for 5e, a book I wrote with Douglas Niles and Stephen Yeardley. It warms my heart to know that DCC authors,
judges, and players use the book as well!

Dungeons & Dragons

Mike Haracz, corporate R&D chef and host of Heroes’ Feast

I’m lucky enough to be in the seventh year of a homebrew Dungeons & Dragons campaign, one I play with friends locally in the Chicagoland area.
</item 105>

<item 106>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
"Thanks to all the reporters, journos, baseball twitter weirdos, acquaintances and friends who had my back over the last 48 hours," Mintz wrote. "And also, of
course, the BBWAA. Community feels good, humbled to be a part of this one. Now, let's enjoy some ball."
</item 106>

<item 107>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I’ve rolled for every character, grinded out all of said characters, 100%-ed the exploration, completed every quest — did all the stuff that would burn anyone
out. Honkai: Star Rail is Hoyoverse’s answer to the Genshin Impact burnout.

The slower-paced turn-based combat, the ability to auto-battle (if your teams are strong enough), and the smaller maps make it the perfect daily game for me to
funnel my interest into without feeling exhausted. The characters are fun, flashy, and easy to latch onto. Should I main the sneaky but elegant Kafka, who uses
damage-over-time skills to whittle her opponents away? Or should I use the brooding Blade, who unleashes huge attacks at the cost of his HP? Ah, I guess I’ll
let my wallet decide — it is a gacha game, after all. —JL

20.
</item 107>

<item 108>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And then I’d just wander, collecting ingredients, talking to Great Fairies, imagining the next adventure.

Tears of the Kingdom feels like someone holding my hands very close as they lean in to whisper, with eyes twinkling, “Can I tell you something?” The ride was
wild; I laughed, I cried. And I can’t wait for the next time, when it’s completely different. —M. Myers
</item 108>

<item 109>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
“A small subset of teams are good to go for the next 10 years, but others have these peaks and valleys, and we were somewhere in between,” Krankel said. “We
weren't in danger of anything going sideways. But we were at a spot where we're like, it would be cool to tether to somebody who has a similar vision, and
somebody that we could work with that would like, de-risk us.”

Netflix

This is the short-term benefit of being bought by a larger company, but there are downsides to relinquishing independence. Having a corporate overseer can
result in rigid production timelines, hindering a studio’s ability to pivot, and despite all of the promises otherwise, developers may be forced to adhere to a
specific tone, vibe or game-development structure. Owned studios are held accountable by people outside of the actual development of a game, and the bigger the
company, the further away its bosses are from the creative process.

The most extreme negative outcomes for an acquired indie studio are, of course, layoffs and closures.
</item 109>

<item 110>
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
</item 110>

<item 111>
Castlevania: Nocturne is a revolutionary epic that does the franchise’s best games justice (The Verge, 2023-09-28T20:06:12+00:00)
But while Nocturne could have easily settled and coasted on classic Castlevania vibes, the new show steps its game up considerably by using the franchise’s
iconic lore to challenge your understanding of what it truly means to fight for freedom, equality, and fraternity.

Set in the late 18th century during the thick of the French Revolution, Castlevania: Nocturne picks up hundreds of years after the events of Netflix’s first
Castlevania series as demon slayer Richter Belmont (Edward Bluemel) makes his way to France in search of vengeance and vampires. Like his distant holy
whip-wielding ancestor Trevor, Richter’s innate talents for magic make him perfectly suited for getting into the family business, and being raised by his
formidable warrior mother Julia (Sophie Skelton) instills in him a profound sense of pride in the work they do.

Image: Netflix

Together, Richter’s raw potential and Julia’s tutelage make him uniquely powerful even from a young age.
</item 111>

<item 112>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
Burrow’s End is a really fun season of Dimension 20. And I say fun because Aabria’s taking us to this wonderful Secret of NIMH, Watership Down — there’s a
certain subgenre. And we find in Dimension 20 that we have our most success when we get specific. It’s not just fantasy, it’s Game of Thrones meets Candyland.
It’s not just a mystery, it’s noir, or it’s Agatha Christie — which is actually two of the Side Quest seasons we’ve done, one of which Sam was a player in. It’s
about getting specific with the comparisons that you’re reaching out to and where you’re drawing inspiration from.

“Cute little critters” is a quite broad, fantastical storytelling genre — within that there’s a subgenre of perhaps the darkest and most grim stories ever told.
</item 112>

<item 113>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
For a moment, Mario gets to be the background.

The brilliance of Super Mario Bros. Wonder is that the choice is one of “and,” not of “or.” The traditional and the topsy-turvy coexist. Across six worlds, the
creators of Wonder offer a menu of familiar stages that, should you like, can be prepared with extra spice — or paired with the family-friendly equivalent of
ayahuasca. That particular drug comparison isn’t flippant: At one point Toad licks the ol’ Wonder Seed, and suddenly he’s riding a dragon.

Wonder Seeds can add a splash of difficulty, but help is perpetually available in a fashion that’s considerate rather than patronizing. Gone are time limits.
Extra lives can be purchased at a low cost with the game’s abundant purple currency.
</item 113>

<item 114>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
I want to know what you’re into right now as well! Email installer@theverge.com with your recommendations for anything and everything, and we’ll feature some of
our favorites here every week.

“There’s a website called RetroAchievements that adds trophies to old-school games. It’s a great excuse to go back and play games from your childhood or games
you never got around to playing.” – Nick

“Fluttermind, the Moonring dev, hasn’t ported the game to Mac yet, but I did discover some of their other games, and I’ve started to play Spellrazor. It’s a
very interesting haunted arcade game.” – Drake

“Just finished The Kids of Rutherford County, the new podcast from the Serial folks, and it was great. Reading Adam Grant’s new book, Hidden Potential. Not done
yet, but it’s excellent so far, especially for someone like me who struggles with imposter syndrome.” – Nick

“Castro, my favorite podcast app.
</item 114>

<item 115>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
Each run where you die doesn’t feel like a loss — the story is simply that propulsive. There are so many weapon and buff combinations to try, you’ll be eager to
hop into your next playthrough, making the Switch’s portability crucial. Hades is for the Greek mythology nerds, but it’s also for everyone.

Stardew Valley

Solo developer and composer Eric Barone created both a game and a phenomenon with this one, which is inspired by the Harvest Moon series. In Stardew Valley you
inherit a farm from your grandfather, and move in as you’re eager to leave the corporate life behind. Farm, mine, fish, and make friends with the locals in
Pelican Town. It’s so easy to think to yourself “just one more day” and then lose hours, days, and months even to building out your farm, wooing a townsperson,
and completing community bundles. The multiplayer is also excellent, as you can share a farm with up to three other players.
</item 115>

<item 116>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
That’s why, of all the games I’ve played this year, the one I want to shout about from the rooftops is Masks of the Masks by Hazel Amber Goswick. The game is an
incredible piece of art: a tabletop RPG presented as a fully illustrated comic book, an homage to Bronze Age superhero stories just as Watchmen did, that
critically explores and examines the violence inherent in its medium. It’s an absolute joy to behold as you flip through it; you can feel the love,
consideration, and attention to detail dripping off of every move and every panel. Then, in play, it’s a revelation; a brilliant blend of Belonging Outside
Belonging and Powered by the Apocalypse that builds on some of the luminaries of both systems to create something that just sings. Plus, it has some of the most
wicked advancement mechanics I’ve run into in years, that both add to the play experience while heightening the ever-looming sense of dread and tragedy that’s
so essential to comics of that time period. Cannot recommend enough.
</item 116>

<item 117>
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
</item 117>

<item 118>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
And I’m slightly disappointed the adorable penguins from the movie didn’t make an appearance somewhere in Wonder’s ice levels.

Have you ever seen a Boo this big? Screenshot by Sam Rutherford/Engadget

But on the whole, Super Mario Bros. Wonder is a marvelous game. Its art and animations have a level of polish that’s practically unmatched by rival titles, and
the addition of Wonder Seeds subverts your expectations and keeps this 40-year franchise feeling new and innovative. In a lot of ways, Wonder reminds me of my
favorite 2D Mario game: Super Mario World. While I wish it didn’t take more than 10 years for Nintendo to create a proper sequel to its last mainline
platformer, if that’s what it takes to get a game like this, I’m happy to sit and wonder what’s next for Mario.
</item 118>

<item 119>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
And all the effort is showing.

According to Joe Pompliano, “The NFL will bring in $20 billion in revenue this year, more than the Premier League, La Liga, Bundesliga, Serie A, and Ligue 1
combined.” Coming to the strategy part, a curious mind would perhaps think can they take a leaf out of the NBA’s playbook and reinvigorate its appeal as it aims
to conquer international audiences?

Can the NFL take a leaf out of the NBA’s grisly past and glorious recovery?

The NFL is already the world’s richest league. Calling it an incredible feat would be a gross understatement. Consider this: the English Premier League, which
is broadcast in over 212 territories, has a revenue of just $6 billion, while football games are primarily viewed in America only. However, the NFL does not
just want to stop at $18 billion.
</item 119>

<item 120>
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
</item 120>

<item 121>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
This is a fantastic opportunity to supplement your library with some of the biggest releases of 2023, like Diablo 4 and Starfield, but you can also find
discounts on essential titles that you may have missed, like Valiant Hearts, Her Story, or Celeste. Below, we’ve highlighted some of the winners from the 2023
Game Awards, but we also featured a larger list of winners from previous years.

Cocoon is the latest title from a studio founded by Jeppe Carlsen, the person responsible for the unsettling narrative platformers Limbo and Inside. This
psychedelic odyssey is a personal favorite amongst much of the Polygon staff and won Best Indie Game during the 2023 Game Awards.

The hyper-stylized, rhythm-based action game Hi-Fi Rush was nominated for a number of categories in the 2023 Game Awards and ultimately took home the prize for
audio design, and with good reason.
</item 121>

<item 122>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Like all great RPG supplements, The Monster Overhaul not only offers answers for these questions and more, it also teaches the reader how to continue answering
them long after these published tables and suggestions are exhausted. A monstrous achievement that should be on every GM’s shelf.

Bonus: Reach of the Roach God

Reach of the Roach God is the hardcover high-watermark of A Thousand Thousand Islands (ATTI), a series of zines, that presents a system-agnostic setting
inspired by the folklore of Southeast Asia. Odoyoq, the roach god, senses new ways it can insinuate itself into the lives of non-roachkind. The three schemes
are presented as both traditional adventures and as collections of facts — about the setting, about the people living there and their motivations, about the
desires of the god and the machinations of its agents. Events will quickly throw a small village, a monastery, and a necropolis into chaos. Two gazetteers and a
sourcebook on the roaches follow, giving the GM ample material to expand the campaign.
</item 122>

<item 123>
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
</item 123>

<item 124>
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
</item 124>

<item 125>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
Also, given he is currently in arbitration with the Yankees, it adds to his trade chances. The reason is that the team won’t want to lose the opportunity to
cash in some money from his trade. The decision appears promising as the team seeks a shift, but the data tells a different story. Gleyber Torres’s Exit Becomes
the Talk of the Town as the Yankees Look for a Rebuild The New York Yankees have been in the news since the league stage ended. First, because of the
possibility of a third-party audit, which was later shunted out. Later, the comments from Aaron Judge brought a lot of attention to the workings of the team,
conflicts, and divisions between the core four. Now it’s the assumptions of changes with the idea of cutting down the $300 million budget for the next season.
One name that is making the rounds for an exit is Gleyber Torres.
</item 125>

<item 126>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—M. Myers

18. Shadow Gambit: The Cursed Crew

Developer: Mimimi Games

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Shadow Gambit: The Cursed Crew may very well be the most bittersweet entry on this list. It is, for my money, one of the best games to be released in 2023. It
is also the swan song of Mimimi Games, one of the most underappreciated studios making games throughout the last decade. Mimimi announced its planned closure
only two weeks after releasing its final game. This makes The Cursed Crew its swan song. It is also the team’s magnum opus.
</item 126>

<item 127>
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
</item 127>

<item 128>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
It had been reported Monday night when the Braves beat the Phillies in Game 2 of the NLDS, ending on a critical base-running play involving Bryce Harper, that
Atlanta shortstop Orlando Arcia taunted about the Phillies' star in the clubhouse after the game.

That report wound up generating plenty of controversy.

Fox Sports' Jake Mintz, one of the two brothers that runs the popular Cespedes Family BBQ account, reported that Arcia had been celebrating after Atlanta's 5-4
win by saying "Atta boy Harper" in the Braves' clubhouse, jeering at the fact that Harper was doubled off on the basepaths after an outstanding catch by Michael
Harris in center field and an impressive relay to get Harper at first to end the game.

The comments wound up coming back to bite the Braves two days later, with Harper homering twice — staring down Arcia after each — as he powered the Phillies to
the 10-2 Game 3 win.
</item 128>

<item 129>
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
</item 129>

<item 130>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
You can even wear them as mourning jewelry.

This Pathfinder 2nd edition-compatible setting has been as enchantingly addictive as the fictional ichor that propelled Ourichor into the renaissance era that
the project is named after. While there are only two exquisitely illustrated supplements on creatures and equipment available currently, I recommend those with
a love of the unusual to keep an eye out for more in the years to come, such as the upcoming Paragons of Luminant Age that introduces NPCs and explores their
motives through the four moons.

Marvel Multiverse Role-playing Game

As a role-player, I’ve spent a lot of time looking for a good lightweight superhero RPG. I’ve tried quite a few but had yet to find one that really hit the mark
for me until I tried Marvel Multiverse Role-playing Game. I have to say, I was initially dubious about this game but it has blown me out of the water.
</item 130>

<item 131>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Even with games still able to appear on PlayStation, it's Microsoft who will be winning out.

Ubisoft may have the streaming rights to Activision Blizzard games for 15 years, but increasingly nowadays game companies make much more money from in-game
purchases, also known as microtransactions.

According to Statista, the firm raked in $5.89bn in 2022 from microtransactions, downloadable content and royalties - more than three times the $1.6bn it made
from selling the games themselves.

Sony gets around a 30% cut of purchases made in-game, though the exact figures will change between games. Either way - it means an in-game purchase in Call of
Duty on PlayStation will now be directly funding a rival.

What do fans think?

BBC Newsbeat spoke to fans at gaming convention EGX this week to get their take on the deal, with Oliver, 16, saying he thought it might be good news for Call
of Duty.

"It will just expand the market for gaming, because it's a company with more money to fund the games," he said.
</item 131>

<item 132>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
The game’s narrative remains intact, no matter what. There never occurs a feeling of the devs trying too hard to make it seem like her missions are stretching
out of their boundaries.

Although they are designed well this time but one has to commend Insomniac’s team to keep a limit on not making MJ’s gameplay moments seem forced or going
beyond a certain point. They serve their purpose without affecting the main plot of Marvel’s Spider-Man 2 or overlapping with Peter or Miles’ stories. In a way,
each character has been given a good amount of time to shine. At times, it may feel like MJ’s playable sequences should have been extended. But it’s nice to see
that the devs decided to not do that; sometimes less is more and fine.

Despite Spider-Man 2 being more of a Peter’s story (in its entirety), MJ’s role has been given equal significance too. There’s a visible growth in her arc
especially considering her profession as a journalist.
</item 132>

<item 133>
A field guide to the vampire authors who were probably vampires (Polygon, 2023-11-09T17:12:20+00:00)
But until the late 20th century, subtext is where those messages stayed buried: charged little winks to audiences that may have led to genre success, but could
never actually be stated out loud by any character on the page.

It would take until the 1970s for those themes to finally take center stage. Not coincidentally, it would take a woman to do it. When Anne Rice’s Interview with
the Vampire reached bookshelves in 1976, it was a watershed moment for vampire novels — the first time a mainstream book had prominently featured vampires that
were gay, campy, and unapologetically fabulous.

For that alone, you might mistake Rice for a classic vampire-infected propagandist for the cause, but the case is a little muddier than that.
</item 133>

<item 134>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
In 2017, the annual film franchise abandoned continuity with the TV anime in order to tell its own original stories without being confined by external events,
allowing them to experiment with CG animation, remake the early episodes of the Pokémon TV series in movie form, and allow Wit Studio, animators on the original
series Attack on Titan, to helm their own movie with 2018’s The Power of Us.

The company did more than simply introduce dynamism into an anime that had long since gone stale in the eyes of many. Greater efforts were made to integrate
Pokémon into the lives of communities in Japan and further afield, both through relief efforts and merchandising campaigns that provided more than toys and
light relief to an aging audience.

Following the March 2011 earthquake and tsunami in Tohoku and Fukushima, The Pokémon Company joined many others in rushing to the aid of those affected.
</item 134>

<item 135>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
We don’t dig into the considerable lore behind FNAF here — there are endless YouTube videos for that. We’re mostly talking about who this film is for and what
to expect.

Does Five Nights at Freddy’s have a post-credits scene?

Yes. More specifically, it has a brief mid-credits scene that rolls less than a minute after the initial cut to black. It isn’t integral to the movie’s lore,
and doesn’t feel like a sequel tease, though it certainly could be elaborated on in a sequel. It’s more of a comic scene involving YouTuber and horror-game
aficionado Cory DeVante “CoryxKenshin” Williams, though he doesn’t seem to be playing himself. But as far as a true post-credits scene that actually plays at
the tail end of the credit roll, Five Nights at Freddy’s doesn’t have one — just a brief, not especially exciting audio-only Easter egg.

Can you enjoy Five Nights at Freddy’s if you haven’t played the games?
</item 135>

<item 136>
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
</item 136>

<item 137>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
As we donned Samus’ suit and explored strange planets, aggressive alien lifeforms could now get right in our faces, forcing us to dodge, strafe, and roll (in
morph ball form, naturally) using all three dimensions. No longer would we sit back and watch as Samus dipped her toe into a pool of lava; in first-person, as
molten fire spread over our visor, we’d really feel the pressure to find that Varia Suit upgrade. And perhaps most importantly, from behind Samus’ visor, we
gained the ability to scan our enemies and environment, collecting and translating logs from the long-dead Chozo aliens who once inhabited these now-hostile
places.

The world of Prime is harsh and unrelenting. (Save points will, at times, be quite far from one another.) But it’s worth buckling down and pushing through the
pain points to discover this world’s secrets. —M. Myers

18.
</item 137>

<item 138>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
However, the NFL does not just want to stop at $18 billion. It wants to become a $27 billion league in 4 years. But it must address a few skeletons in its
closet before reaching that goal.

If you were around in the 1970s (that would make you at least 50 years old today), you would know that the NBA did not have the mass appeal that it enjoys now.
With average game attendance hovering around 8,000 a game, it was one of the darkest periods of the basketball league. Drug abuse, brawls on the hardwood court
that sometimes spilled over onto coaches and players – it wasn’t a pretty sight. As reported in the Washington Post, even though there are no reliable figures
on cocaine use by players, “estimates by people in the game range from 40 percent to 75 percent.”
</item 138>

<item 139>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
There’s no comics-style backstory that demands pre-movie study.

Still, complete newcomers checking out the movie to see what the fuss is about may be confused for other reasons. The movie’s backstory is parceled out
awkwardly, in ways that are sometimes confusing. Characters’ decisions don’t always make sense. And there’s as much family melodrama as thrill-ride scares.
There isn’t much you can do about it except assure yourself that any confusion you experience in watching it isn’t just you. The movie is kind of weird, and not
because of some missing fan-only information that unlocks all its inconsistencies. The for-the-fans vibe Blum described applies more to whether the average
person will care about this story, not whether they can understand it.

Will Five Nights at Freddy’s experts enjoy the movie more?

Longtime fans hungering for an exploration or expansion of the game series’ continuing mythology should prepare themselves to see something more simplified.
</item 139>

<item 140>
A field guide to the vampire authors who were probably vampires (Polygon, 2023-11-09T17:12:20+00:00)
Vampire fiction has a long and distinguished pedigree in English. From the moment that Robert Southey introduced the British Isles to the concept of the
coffin-sleeping undead at the turn of the 19th century, the authors of vampiric stories have mirrored the changing face of the society that reads them.

We're spending a week diving deep into the stories behind your favorite vampires. Who says we only get to celebrate vampires at Halloween?

And yet, scholars have largely turned a blind eye to one lingering question: Which of these authors were, themselves, nosferatu? Was night-stalking Lord Byron
secretly a daywalker? Could it be that Anne Rice’s innate understanding of deathless sexiness is itself a result of her fellowship in the camp of the undead?

Until we understand which writers have been secretly propagandizing for Dracular overlords, our understanding of the place of vampires in anglophone culture
will never be fully complete.
</item 140>

<item 141>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
The Merovingian’s wife, Persephone, notes that they are very hard to kill — before she kills one of them with silver bullets. While the twin ghosts get
significantly more screen time in Reloaded, the world of the films gets much more interesting when you realize that they are just two members of a whole
assortment of ghoulies, and a superhuman kung fu god isn’t the only cool thing a character can be in these movies.

The Elder Scrolls: Everywhere

The fantasy of the Elder Scrolls games often presents as very straightforward. With the exception of Morrowind, each of the games starts out as a pretty
up-the-middle fantasy setting, with nary a twist of any kind. But a big reason Elder Scrolls games have an enduring fan base is down to the fact that beneath
the surface, there is always weird shit to find. Like vampires! And in keeping with the open-ended role-playing philosophy the series espouses, you can also
become a vampire — it kicks ass.
</item 141>

<item 142>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
So an age-old hero in a green tunic has to step in. We all know the beats — how could you possibly make that into anything new?

Tears of the Kingdom definitely didn’t seem like it was poised to make that happen: a sequel to one of the most popular Zelda games ever made, originally
conceived as DLC, and built on the same map. Yet, it is something else entirely. It’s not just that Breath of the Wild was a rough draft for Tears of the
Kingdom — it’s that the entire Zelda series was a collection of stepping stones that led in winding, influential pathways to this wacky, wonderful, and
thoroughly new world of Hyrule.

I mean, Ultrahand alone. Just absolutely slathering pieces of wood in what amounts to magical Gorilla Glue and watching in wonder as the game’s physics engine
roars to life in response.
</item 142>

<item 143>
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
</item 143>

<item 144>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
Mary’s gameplay missions end up increasing the overall quality of Spider-Man 2. All things considered, it is great to see Insomniac improving on this aspect
instead of removing it completely.

ADVERTISEMENT Article continues below this ad

Marvel’s Spider-Man 2 is now available on PlayStation 5 worldwide.

Watch This Story: The Console Wars Are Heating Head-to-Head: Xbox and PlayStation Fans Battle Over Which Custom Controller is Better, Starfield or Spider-Man 2?
</item 144>

<item 145>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
He said, “NASCAR is in a tough situation because they had to deliver more money as well and clearly if they went this route, that’s a good indication that’s
because they had to go this route to deliver more money for the industry.”

While NASCAR secured an impressive deal, there could be downsides to it and Stern explained it beautifully.

Adam Stern points out a key potential drawback with NASCAR’s new media rights deal

Safe to say, NASCAR has been struggling to keep their teams happy in terms of profitability. Since the introduction of the Next Gen cars, it has only become
more difficult for the Cup Series teams and teams in other competitions. While they have taken a commercial hit, they have piled up pressure on NASCAR to help
out in this case.

ADVERTISEMENT Article continues below this ad

In addition to that, Sports Business Journalist Adam Stern detailed one important issue with the new media rights deal. Speaking on the same podcast, he said,
“When you look at the deal with Warner Bros.
</item 145>

<item 146>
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
</item 146>

<item 147>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Poetry for Neanderthals Good game is good. Fun time be had by all. Me think you enjoy. That may sound like word crimes, but it’s the gist of playing Poetry for
Neanderthals. Up to six players are tasked with getting their team to guess a word or phrase using only single-syllable words. And if you don’t, be prepared to
get whacked with an inflatable club.

Price: $19.99 Amazon Walmart Target

Disney Illusion Island (Nintendo Switch) Disney Illusion Island is a terrific intro to 2D side-scrolling “Metroidvania”-style games for kids. The art style is
cute and fun, you can play with up to three others in co-op mode, and if anyone is ever struggling and gets dangerously low on health, you can give them an
in-game hug to restore their vitality.
</item 147>

<item 148>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
wasn’t consigned to the newcomers, though. Larian Studios, fresh off two years of early-access development and riding the reputation it had garnered from
Divinity: Original Sin 2, saw fit to release a role-playing game in which you can kill off nearly every main character the moment you meet them. Remedy
Entertainment — let’s be honest, this group has always been strange — made a sequel that’s equal parts horrifying, hilarious, fun, and fabulous. And Nintendo?
Well, Nintendo had another banner year. That’s no surprise. The real surprise? It finally let go, and let players toy with the digital molecules of its most
revered series. More on this below.

As the year comes to a close, it’s intoxicating to see developers of all sizes, in every genre, with every tier of budget, mining the depths of interactive
design, branching this way and that as they follow their respective veins of gold. They’re nowhere near the bottom of that particular expanse, of course — and
that’s a heartening thought.
</item 148>

<item 149>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The book itself has a stunning and distinct art style that immediately transports you into the doom metal fantasy of the setting; but that’s only a small part
of its allure.

Unlike many TTRPGs that one merely has aspirations of playing one day, Mörk Borg does everything in its power to make the game easy to run. Although it’s a
short read, no line is wasted. Even item descriptions are dripping with hints at nefarious deeds one must have done to acquire them. The optional classes are an
absolute delight for those of us that savor the idea of playing the unsavory. From the esoteric introverts that choose to make their hovel far from prying eyes
to the unfortunate discarded-at-birth cutthroats who’ve had to scratch out a living any way they can, there is something for everyone. There is always the
option of creating something more tailor-made if none of the classes are appealing, but I appreciate that Mörk Borg offers beginner-friendly ideas and
archetypes to help you create something that fits right into the gritty setting.
</item 149>

<item 150>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
I can’t recommend it enough. Grab a copy of the PDF, turn down the lights, and start mapping your own haunted house!

The Luminant Age

I became an immediate fan of Luminant Age after being invited to be a contributor. What caught my eye at the start was the Four Humanities ancestries named
Blood, Clay, Silk, and Horn. This year, many of my Thursday mornings have been a whirlwind of weird as our playtest party encounter teleporting flickrats, heal
via esseweaving, and get hunted down by cultists in stryx bonemasques. The city we’re in, Ourichor, is built on giant oil-rig-like platforms in the open ocean.
There are no sun nor stars, but three moons... that you’re allowed to see.

Also, did I mention the predominant religion featured, the Angelites, memorialize their dead by preserving their eyeballs? You can even wear them as mourning
jewelry.
</item 150>

<item 151>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Of the two Spider-Mans, it’s Miles who feels more alive with the possibility to break free of expectation and canon

Narratively, juggling two Spider-Mans requires a different kind of deftness. Two villains new to the series take center stage — Kraven the Hunter and Venom — as
well as a returning cast of nearly every villain from the previous two games. Without delving into spoilers, a large majority of that cast is sidelined early
on, leaving Kraven and Venom as our principal antagonists, albeit with large roles for returning villains the Lizard (who made a brief appearance in Miles
Morales) and Mister Negative. There are others besides them that should delight comic fans, setting up future conflicts for either expansions or the presumed
Spider-Man 3 to tackle. If what you come to Spider-Man for is spectacle and villainy, Spider-Man 2 has the goods and then some.

As for our heroes, Miles and Peter return from their individual outings for a dramatic team-up.
</item 151>

<item 152>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
We’re coming up for air from our coverage of The Game Awards to loop our readers in on some of the best deals happening this weekend. If you’re looking to
experience some of the winners from the 2023 Game Awards for yourself, you can find discounts on a variety of titles on Steam. Some other highlights you might
want to check out include a sitewide sale on Blu-Rays from The Criterion Collection, and the Xbox Series X matching its Black Friday price on Walmart and
Amazon.

As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the
best-selling products that have made a recent appearance on our site.

The best gaming deals this week

Steam is discounting many contenders from the 2023 Game Awards and winners from the past nine years.
</item 152>

<item 153>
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
</item 153>

<item 154>
Castlevania: Nocturne is a revolutionary epic that does the franchise’s best games justice (The Verge, 2023-09-28T20:06:12+00:00)
It’s a war between undead ghouls like Drolta Tzuentes (Elarica Johnson) manipulating mortals from the shadows, selfish humans like a power-hungry Abbot
(​​Richard Dormer), and agitators like summoner Maria (Pixie) who want to dismantle the entire oppressive system of power that makes France a formidable global
presence.

Image: Netflix

Narratively, Nocturne’s focus on another brooding Belmont and its depiction of late-18th-century France as a country overrun by literally vampiric aristocrats
drunk on the promise of a new messiah make the new series feel true to the essence of Castlevania. What makes Nocturne’s deep dive into this alternate history a
worthwhile watch, though, is the way it presents France not just as a crumbling monarchy in the throes of a heroic social uprising but also as a colonial nation
whose pivot to democracy at home can’t be divorced from its history of committing unfathomable atrocities abroad.
</item 154>

<item 155>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The game also sheds its predecessor’s odious Spider-Cop bits in favor of establishing a deeper connection between the Spider-Mans and their city, giving the
game room to breathe while further immersing you in its heroes’ worlds and struggles.

And then there’s the gameplay. For my money, there are few experiences more enjoyable in gaming than swinging around New York City with Spider-Man. It was fun
in the early 2000s, and it’s still fun now. And with a bigger map to explore (and wings to fly, if you so choose to use them), there’s basically no limit to the
fun you can get up to. The deployment of two protagonists is seamless — Peter and Miles play differently, bringing their own stories and desires to the table —
and switching between them is effortless. It’s also the rare open-world game that doesn’t feel bloated with missions and side quests, instead leaving you
wanting more Spider adventures. —PV

7.
</item 155>

<item 156>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
When we award the Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth
fitting into your schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .

It appears, at first glance, that Valve cribbed from Nintendo’s playbook with the Switch OLED, for which Nintendo upgraded the device’s screen but not its guts.
In terms of raw power, the Steam Deck OLED is identical to the original Steam Deck. Valve says this synchronicity is meant in part to continue to provide
developers with a single goal when optimizing their games — though it promises that the Steam Deck 2 (which the company hopes to release in two to three years)
will have a generational power leap.

For those who haven’t tried a Steam Deck, though, I wouldn’t wait for its sequel. Because while Valve hasn’t upped the horsepower, it has improved practically
everything else.
</item 156>

<item 157>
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
</item 157>

<item 158>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
The great thing about Baldur’s Gate 3 is how it centers all that weird stuff — like Astarion, a haughty elf that you can either play as or recruit to your party
very early on, and guess what? He’s a vampire! And dealing with his vampirism is a huge part of the game, should that be something you want to do.

The Matrix Reloaded: The Merovingian’s Henchmen

Like a lot of ideas in the Matrix movies, a seemingly throwaway line leads to a blink-and-you’ll-miss-it scene with wild implications for everything you’re
looking at. In The Matrix, The Oracle tells Neo that things that go bump in the night are in fact real, the result of a program misbehaving, an error in the
virtual world of The Matrix. In The Matrix Reloaded, we meet some of those misbehaving programs in the form of the Merovingian’s henchmen.
</item 158>

<item 159>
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
</item 159>

<item 160>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Our campaign is called The Heartsguard Saga, and it’s based off Deven Rue’s map of a place called Euphoros. My players are at around level 15 and I frequently
give them a variety of amazing and unique gear that I’ve dreamed up all on my own... which they go on to forget they have, and never use. We used to play in
person, but since the pandemic I run the game virtually online from my house. I put a camera hovering over my gaming mat, and make a labeled grid for the
players so they call out, “Move me from A5 to B10.” During important rolls, I even make my players face their camera toward their dice for added suspense!

Petrana Radulovic, entertainment reporter

I’d wanted to play Dungeons & Dragons since I was in high school, but I never knew how to get into it.
</item 160>

<item 161>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
The “intensity” of baseball in L.A. isn’t the same as it is in, say, St. Louis or Boston or any other city where athletes are the biggest celebrities in town.

Advertisement

But by the middle innings, Dodger Stadium is packed, and by the late innings of playoff games, the place has the over-the-top intensity of a Michael Bay car
chase (Mookie Betts as Bumblebee). More than one opposing pitcher this season had to tweak his PitchCom device to deal with the late-inning noise that came from
such a massive ballpark, one that once again held the largest total attendance in baseball this year.

“You’ve got a four-deck stadium,” Freddie Freeman said this summer. “It’s the only one in baseball. You’ve got 50,000 people, every single night here. For them
to go out of their way to make you feel good when you’re doing your job, it means a lot. I do appreciate it.
</item 161>

<item 162>
Castlevania: Nocturne is a revolutionary epic that does the franchise’s best games justice (The Verge, 2023-09-28T20:06:12+00:00)
As strong and different as the season starts, by its last two episodes, Nocturne does start to feel a bit like it’s rehashing moments from the first show — if
not in exact form, then in terms of how neatly it brings its plotlines to a close. None of that’s enough to keep the show from hitting all the right notes,
however, and by the time you hit the finale, there’s a solid chance you’ll already be hoping for more.
</item 162>

<item 163>
A field guide to the vampire authors who were probably vampires (Polygon, 2023-11-09T17:12:20+00:00)
As a result, its influence codified many of the basic elements of vampire storytelling for the next half-century or more: the foreign, undead aristocrat whose
cosmopolitan charm and suave allure stood in for English fears and paranoias about the allure of other nations and races; the bloodsucking conversion process
(targeted, invariably, against either women or the more effeminate among the male set) that reads alarmingly like seduction; the tricks and traps of the vampire
hunters that range from wooden stakes to garlic to sunlight to good old simple beheadings.

Stoker’s own biography is almost the inverse of his noble-born immortal count, but it’s still fittingly enigmatic for the writer of the seminal work of undead
fiction. Born to a middle-class Protestant Irish family in the 1840s, Stoker’s life grew progressively more bizarre: Among other things, he took a keen interest
in the occult studies of the Hermetic Order of the Golden Dawn, as well as the history and practices of the Freemasons. Cultivating a public reputation?
</item 163>

<item 164>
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
</item 164>

<item 165>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 165>

<item 166>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
As the show develops, the lessons from the game form the basis of a pseudo-episodic tale about Madoka’s life at the company. The struggle to connect with a new
client is paralleled by the way pokémon won’t listen to you until you’ve proven your worth with gym badges. Learning and improving on the job is the experience
that turns a flailing, floundering Magikarp into a job-leading Gyarados. And so on.

The show can come across a bit silly in places, and it struggles with communicating itself by making its Pokémon overlay at times difficult to take seriously.
But there’s heart: there are plenty of touches that represent a series made with love, such as how characters have their own sprites integrated into the
gameplay of Pokémon Red.

With PokéTsume, Pokémon isn’t just a virtual journey to become a champion. It’s a lesson we take with us into our daily lives long after our adventure is at an
end.
</item 166>

<item 167>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
While it’s easy to mark 2016’s Pokémon Go as the key turning point for Pokémon in its appeal to older demographics — and it certainly was significant — the
framework for this success was paved far earlier by experiments in diversifying what Pokémon could be, whether that be through experiences like Garden or the
transformation of the anime to tell a greater array of stories within this ever-expanding universe.

For the first time, external partners were being brought in to expand the world of Pokémon beyond Ash Ketchum. OLM, long-term Pokémon animation studio since
1998, passed the baton to other studios with the production of a spinoff series: Pokémon Origins. While the studio did assist in production and animated the
finale for the four-episode series, the rest of production was a collaborative effort led by Production I.G and Xebec, and proved to be a hit with audiences
craving something new from the world of Pokémon.

Pokémon Concierge. Image: Netflix

This was just the beginning.
</item 167>

<item 168>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
Here's what you need to know about the controversy.

Bryce Harper Atta Boy controversy, explained

It all begins with the play. In Game 2, Harper led off the top of the ninth in a one-run game with a walk. J.T. Realmuto flew out to center for the first out,
but on the next play, Nick Castellanos lifted a deep fly into right-center. It appeared it would be extra bases, and if Harper took off, he'd be able to score
the tying run on the play.

The problem for the Phillies was that Harris made a leaping grab up against the wall to rob Castellanos of the hit. Harper had well since rounded second on his
way to third, but the throw from Harris missed both cut-off men by second. Austin Riley, however, ran in and scooped the ball and made an impressive throw to
Matt Olson to nab Harper and end the game.
</item 168>

<item 169>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
When you watch videos of it in motion, it simply makes you want to play it, to feel that movement, that motion, for yourself.

This isn’t just because the series’ energetic action is unique, but because you decide exactly how your robot feels: how quickly its missiles get a lock, how
fast its generator recharges, how far you boost when you swing your laser sword. Swapping components around as you scrutinize competing weight and power
requirements is an engaging puzzle all its own. You become intimately familiar with a screen-filling spreadsheet of stats because all of those numbers add up to
something that feels real. Tactile. Earned.

Because nothing else feels like Armored Core. —CA

Related Armored Core 6 brings mecha to the masses

9. Jusant

Developer: Don’t Nod

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Boulderers, or rock climbers who don’t use safety gear but also don’t ascend very high, have a word for the routes they climb: problems.
</item 169>

<item 170>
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
</item 170>

<item 171>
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
</item 171>

<item 172>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
For me, Project ECCO found that balance.

A story of time travel and cosmic horror, Project ECCO is easy to get into and relatively quick to play (three to 10 hours per game). Between the hundreds of
narrative prompts, unlocking various time travel “devices” (coins, dice, tarot cards, etc.), and the absolutely stunning layout, this is one of my favorite
TTRPGs, period.

Played in the pages of a yearly planner, Project ECCO hits every beat of a good time-travel story: time loops and timeline divergences, a shady and controlling
Time Travel Agency, and an unknowable cosmic Entity consuming spacetime. As you play, you (literally) burn through the days of your planner, creating an
artifact, marked and changed by the telling of your agent’s story.

For an example of gameplay and a masterfully produced actual play, listen to the Project ECCO miniseason of My First Dungeon with game designer Elliot Davis.
</item 172>

<item 173>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
If you want curated lists of our favorite media, check out What to Play and What to Watch .

Retellings are compelling because they allow writers to toy with readers’ preconceived notions of how the story “should go,” both in terms of genre conventions
and in terms of plot. We know Little Red Riding Hood will go to her grandmother’s house, where she will find that her grandmother has been eaten by a wolf, just
as we know Spider-Man will be bitten by a radioactive spider. The fun, both for the author and the reader, comes in deviating from those norms — in finding new
ways to tell old tales.

With Marvel’s Spider-Man 2, Insomniac Games attempts something similar.

Mainstream Spider-Man stories are increasingly Spider-Men stories, and Spider-Man 2, the third Spidey game from Insomniac, is no different.
</item 173>

<item 174>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Players take on the role of soldiers and other hangers-on just trying to make it out alive. The heady mix of dice-driven gunplay and a playing-card-style
encounter creation makes it easy to run. But the fun begins even before that with character generation, which uses old school randomized tables to simulate an
entire military career. If you’re looking to get your video gaming buddies around the table for something that doesn’t require a headset or shouting down
pre-teens in a glitchy public lobby, the all-inclusive starter set comes highly recommended.

Project ECCO

It’s a near-impossible task to get a consistent group together, so solo TTRPGs have become my primary method of gaming. However, the barrier for me is finding a
game with a balance of narrative and mechanics that isn’t overwhelmingly crunchy, but also isn’t open-ended to the point of choice paralysis. For me, Project
ECCO found that balance.
</item 174>

<item 175>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
She said that reporters abstaining from writing on his comments would be akin to "protecting players from themselves."

She also went on to say that what Arcia said wasn't a slur or hateful, and added the only reason anyone was concerned about it was because "they know it would
motivate Harper to beat [the Braves]. Which implies the Braves do not feel they can handle a motivated Bryce Harper and are willing to suggest that is why they
lost the other day."

"I didn't say something sooner because I thought this was overblown," Janes continued. "And frankly, I thought it wouldn't help. But I am genuinely disgusted by
the way some media members are acting like a reporter was in the wrong for this. He wasn't.

"And if the Braves let this be the story of their series, that's on them. Win and it goes away. Period."
</item 175>

<item 176>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
“Those slavering jaws; the lolling tongue; the rime of saliva on the grizzled chops.”

This is Angela Carter, not on Venom, but on the wolf from “Little Red Riding Hood” in The Bloody Chamber, her collection of reimagined folk and fairy tales.
It’s actually from “The Company of Wolves,” which is one of three retellings of “Little Red Riding Hood” in the collection, each with its own spin on the
familiar tale.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences. When we award the
Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth fitting into your
schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .
</item 176>

<item 177>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Over 100 hours later, I’ve leveled up every single character and played all the main story missions and an unknowable number of optional missions, and I’m still
not sick of this combat… or the kooky cast of characters that grows all the time (shoutout to the Deadpool DLC).

No matter how sick of Marvel you might be, give Midnight Suns the chance to win you over with its clever combat. And once you’ve gotten hooked, you might find
yourself sticking around to chuckle at Wolverine attending Blade’s book club (yes, that’s a storyline in this game). It’s worth your time, and you can take that
from me, a person who — again — spent over 100 hours on it. —Maddy Myers

21. Honkai: Star Rail

Developer: Hoyoverse

Where to play: Android, iOS, PlayStation 5, and Windows PC

I have been a... pretty die-hard Genshin Impact player since launch.
</item 177>

<item 178>
The best new TV series on every streaming service (Polygon, 2023-10-25T16:09:11+00:00)
Our latest update added Castlevania: Nocturne, Gen V, Hijack, and The Continental.

The best new shows on Netflix

Castlevania: Nocturne

Creator: Clive Bradley

Cast: Edward Bluemel, Thuso Mbedu, Pixie Davies

To say that the follow-up to Netflix’s Castlevania had a lot to live up to would be an understatement. Based on Konami’s acclaimed action-adventure game series
and produced by Texas-based Powerhouse Animation Studios, the original 32-episode adult animated series was an unmistakable success for the streamer when it
premiered in 2017. Chronicling the adventures of Trevor Belmont, the last surviving descendant of a long line of monster hunters, and Sypha, a powerful magic
wielder hailing from a reclusive tribe of magicians, the series followed the pair as they joined forces with Alucard, half-human son of Dracula, to slay his
vengeful father and save humanity from the threat of extinction.
</item 178>

<item 179>
MLB Winter Meetings tracker: Live updates on news, rumors, signings and trades for 2023 free agency (Sporting News, 2023-12-03T23:24:00+00:00)
NY Post's Jon Heyman reported Miami is at least believed to be listening to trade packages for its young starters, including Jesus Luzardo, Braxton Garrett and
Edward Cabrera, among others.

Alex Verdugo 'expected' to stay with Yankees despite potential Juan Soto trade

Date: Wednesday, Dec. 6

Source: Jon Morosi, MLB Network

The Yankees acquired Alex Verdugo yesterday from the Red Sox. With the team's reported interest in Juan Soto, there was some speculation that Verdugo could be
flipped to the Padres, however, MLB Network's Jon Morosi reported that New York is "expected" to keep the outfielder rather than include him in a deal with San
Diego.

Juan Soto trade to Yankees 'is likely'

Date: Wednesday, Dec. 6

Source: Jack Curry, YES and Brandon Tierney, WFAN

New York landed Alex Verdugo last night in a deal with the Red Sox.
</item 179>

<item 180>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
– Nick

“Castro, my favorite podcast app. I appreciate the way that it treats episodes more like emails so I can queue, save for later, or delete them individually.
After using it, I can’t move to any other podcast app.” – Mike

“Found the show Detroiters. Really fun 30-minute comedy starring Tim Robinson and Sam Richardson, with their sensibilities.” – Travi

“I’m playing a game called Chants of Sennaar right now, and it is unlike any other puzzle / logic game I have played. You wake up in a tower with different
classes of people on each level, and they all speak different languages (and obviously, you don’t know any of them). You try to learn each language through
context from people or environment. It is super chill but challenging.” – Bahadir

“I stumbled upon the Beli app for tracking and discovering restaurants, and it is by far the best option for that sort of thing, far better than a crowded
Google Maps or noisy FourSquare.
</item 180>

<item 181>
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
</item 181>

<item 182>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
The friendly little flowers scattered across each level will even shout words of encouragement or funny quips as you run by. But the impressive part is that,
even in a relatively straightforward platformer like this, there’s a sense of community that makes this world feel more lived in than a lot of epic RPGs.

You’ll find a number of familiar baddies along with some new foes across an incredible range of environments and levels. Wonder features six main worlds each
with a distinctive theme. But within those, you’ll still run into reimagined haunted houses, pirate ships, underwater stages and more. One twist for this game
is the addition of badges, which are earned by completing specific levels and some may even be required to find secrets or reveal alternate exits. Some allow
you to jump farther or float, while others make extra coins appear. There are even protective badges, like the one that automatically saves you if you fall into
lava or poison.
</item 182>

<item 183>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
I played a one-shot with some friends I was reconnecting with and we mostly group game mastered. We played a gang of messy screw-ups who didn’t hugely get
along, my character had traded her old gender to the fae over the summer, and we tried to investigate a potential monster hunter, a NPC most of our characters
found too cool to talk to. There was a gag about someone doing a club remix of “Danny Boy” at a memorial service and the group chat with those friends is still
named “Danny Boyz (The Pipes, The Pipes).”

Mörk Borg

Jasmine Bhullar, writer, content creator, executive producer of DesiQuest

Of the games I delved into this year, although several afforded hours of entertainment, I felt myself repeatedly returning to one in particular. Although Mörk
Borg was released in 2020, it was only in 2023 that I happily stumbled upon it and was able to somehow get a table together to run a game.
</item 183>

<item 184>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Peter’s plot involves a retelling of the Venom origin story, with beats that will be recognizable to those even passingly familiar with the Spider-Man mythos.
If Spider-Man 2 is a game of retellings, Peter’s story clings most closely to the canon. If you’ve seen Sam Raimi’s Spider-Man 3, you’ll know the gist of what
to expect when the symbiote finds its way to Peter. It isn’t until the late game that Peter’s story starts pushing more strongly against our canonical memories
and into something more unique to Insomniac.

Miles’ story takes more liberties. Hailey Cooper, Miles’ love interest from his solo game, returns here, taking more of an MJ-esque role and carving out her own
identity separate from Miles’. American Sign Language is featured heavily throughout Miles’ missions because of Hailey’s presence, feeling as natural and
integral to the story as anything from the canon.
</item 184>

<item 185>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
Nostalgia sells in 2023

Epic’s decision to turn back the clock might seem small to anyone who hasn’t dropped in off the Battle Bus, but it’s an interesting reflection of the state of
gaming right now. Games — and gamers’ tastes — are increasingly following the wider entertainment trend of digging up familiar stories and repackaging them.

Game developers seemed to believe for a time that cutting-edge graphics and hyper-realism were what consumers really wanted, but gamers’ appetites have trended
toward retro visuals, nostalgia and familiar game worlds more and more. That lower bar for visual fidelity also opens the doors for inventive indie games that
don’t rely on big budgets to shine, but the world’s biggest game developers are riding the wave too.

This year’s hit new Zelda game Tears of the Kingdom literally built a new game on top of the old one and remains a strong contender for Game of the Year.
Competition is stiff though, more so now that Nintendo just casually dropped Super Mario Bros.
</item 185>

<item 186>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
The only difference was that Janes did not name the player.

The reporting of Arcia's comments proved to be divisive across the baseball community. Among the most prominent to call out Mintz was Rizzo. The "High Heat"
co-host said she was irritated by "bloggers or podcasters" going into the clubhouse and "ruining it for the rest of us" when "some jackoff comes in at the end
of the season that gets a credential, God only knows why." She called the clubhouse "a sacred place" and defended the players who were upset by the reporting of
Arcia's comments, before she called Mintz out by name.

MORE: Every time Nick Castellanos has interrupted a somber moment with a home run

"First of all, this guy, Jake Mintz, that's not even a reporter," Rizzo said. "That's taking away from true reporters and true journalists.
</item 186>

<item 187>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 187>

<item 188>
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
</item 188>

<item 189>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
Win and it goes away. Period."

The incident elicited a response from the Baseball Writers Association of American (BBWAA), which defended Mintz, a BBWAA member.

"For the record, Jake is a BBWAA member in good standing and has earned the right to be credentialed through his hard work and quality baseball coverage," the
BBWAA wrote in the statement. "To assert otherwise, in vulgar terms, is both unprofessional and unacceptable. The BBWAA is deeply troubled that the league's own
network would permit the disparaging of one of our members in this fashion. Scrutinizing our work is part of the territory but comments such as these should
have no place on MLBN."

Following the backlash to her comments, Rizzo apologized on "High Heat" to Mintz and the BBWAA. She said her comments were "completely inappropriate, it was
inaccurate and it was beyond unprofessional.
</item 189>

<item 190>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
While his developers imagine Link as a blank slate for players of all identities, Sarah Stang contends that Link’s gender expression has never been incorporated
into that vision. “Though featuring an androgynous protagonist can be viewed as progressive in a Western context,” she argues, “Link’s design fits in with
Japanese cultural preferences and was therefore not an overly risky choice for Nintendo.”

Breath of the Wild’s gender trouble continued closer to release, as a series of leaked screenshots revealed Link’s encounter with the character Vilia outside of
Gerudo Town, the all-female city in Hyrule’s desert. The screenshots suggested a transphobic punchline about crossdressing, and the game would deliver on the
joke (the quest being a necessary step to completing the game’s true ending). But when the game was released weeks later, players went on to find queer
expression and even joy in the wilds of Hyrule. A crossdressing Link was genuinely embraced among artists, cosplayers, and authors of fan fiction, and queer
expressions were captured in poetry, art and prose.
</item 190>

<item 191>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
Stern then pointed out how the media rights revenue plays a key role in sports as he used the MLS as an example.

He said, “You look at MLS. MLS takes a big deal with Apple, almost all of their games behind the Apple TV’s paywall. That was the money they could get and they
had to deliver for their industry. Their industry is expected to be a growing business and one of the most sporting ways to be a growing business in sports is
to have growing media rights revenue.”

While he explained that it was a similar case with NASCAR, he added one more angle because of which this deal possibly materialized. It is no secret that the
cable universe has been declining. As Stern discussed, every quarter, there is a drop in a couple of percentages of subscribers, which is very concerning.

This is one of the reasons why NASCAR did not want to gamble solely on cable users.
</item 191>

<item 192>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It was an ambitious promise, to be sure, but four years and a whole pandemic after the studio announced the long-awaited sequel at BlizzCon 2019, it’s here, and
it’s fantastic.

But Diablo 4’s marriage of tone, action, and role-playing isn’t what makes it so good. In addition to all of those other things, Diablo 4 is the best launch
we’ve seen for a new “living game” in recent memory.

With the likes of Destiny, Anthem, and even Diablo 3, it was clear from the start that there were some nuggets of potential. But being a fan meant slogging
through mountains of frustration just to taste a morsel of what you’d hope those games would become. Playing these games early on was a kind of gamble.

Diablo 4, however, is unlike any of those projects, because its systems were deep and nuanced from the start, enough to spend hundreds of hours growing your
character. And there is already loads of content to support that kind of time investment.
</item 192>

<item 193>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
There have been many, many games in the franchise, but none have reached the heights of Armored Core 6: Fires of Rubicon. The levels have never had such ruined
beauty, the enemies have never been as satisfying to fight, and the characters have never been more endearing. An ingenious new game plus mode packs the game’s
story with surprises while you continue to build out your arsenal.

Perhaps the decades-long wait for a new Armored Core game is part of the reason, because the lessons FromSoftware learned creating and popularizing Dark Souls
are evident here. Bosses now put you through dastardly skill checks in classic Soulsian fashion. Many of them tower over the landscape, making you, the pilot of
a giant robot, feel small. These set-piece fights are some of the most thrilling moments you could play in a game this year. They certainly have some of the
most memorable lines.

But Armored Core 6 doesn’t just get badass one-liners stuck in your head; its gameplay lingers, too.
</item 193>

<item 194>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I played Marvel’s Avengers, too, and this isn’t that. It might seem like it’s going to be at first, because Midnight Suns makes the grave error of introducing
Iron Man and Doctor Strange as its tutorial characters, and these two might just be the most irritating characters in the entire video game. (I have beaten the
game, so I am allowed to make this call.) You must press on and give Midnight Suns time to win you over. Because it has so, so much more to offer than it may
appear in its first few hours.

Picture the romance and humor of Fire Emblem: Three Houses, combined with the high-stakes tactical battles of XCOM 2 — that’s what Midnight Suns becomes in its
mid-game and endgame. It’s a card-based strategy game, and each hero has their own customizable deck. I started off favoring Captain Marvel, Magik, and Blade,
simply because their moves and hilarious dialogue kept me entertained, but I soon realized that every single character has something exciting or unexpected to
bring to the battlefront.
</item 194>

<item 195>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Metroid Dread $ 40 $ 60 33 % off $ 40 $ 40 $ 60 33 % off Metroid Dread is the fifth mainline entry in Nintendo’s storied franchise. The 2D side-scroller is a
direct sequel to Metroid Fusion, a Game Boy Advance title from 2002. Read our review. $40 at Amazon (digital)

Cuphead (Nintendo Switch) $ 28 $ 40 30 % off $ 28 $ 28 $ 40 30 % off Inspired by the animated cartoons of the 1930s, Cuphead is a platformer and bullet-hell
game with a stylish nod to old cartoons. It’s also an unforgiving platformer with a high skill ceiling and little room for error. The Nintendo Switch cartridge
version includes the Delicious Last Course DLC expansion, adding Ms. Chalice as a playable character.
</item 195>

<item 196>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
It’s an integration of the morals of the franchise into our daily lives that epitomizes a 15-year transformation of the Pokémon brand.

The 2021 remake of Pokémon Diamond and Pearl. Image: Nintendo

To understand this, we must first cast an eye back to 2006. During the preparation for the launch of Pokémon Diamond and Pearl for the Nintendo DS, developer
Game Freak found the series at a crossroads. Sales had been on a steady decline since the original release, with the Hoenn GBA games at the time holding the
distinction as the worst-selling mainline titles in the series. The reality was that the original generation of players had graduated from playing Pokémon, and
new generations simply weren’t interested. Something had to change.

In response, the company launched the Japan-only Pokémon Garden via the country’s online Yahoo! Kids portal, an interactive experience taking you on a live tour
through the history of Pokémon, featuring mini-games and new information on the yet to be released Diamond and Pearl.
</item 196>

<item 197>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
In much the same way, the gameplay feels surprisingly modern at a distance, but on closer inspection, you start to see how this proto-immersive sim is actually
what inspired so much modern game design. You have to rely on your own curiosity, caution, and cunning to navigate the halls of Citadel Station and upgrade your
hacker into a cybernetic death machine. It’s a game that expects a lot from the player (and a little save scumming), but the experience is just as rewarding as
it was in 1994. —CA

Related The System Shock remake does something remarkable

32. Star Wars Jedi: Survivor

Developer: Respawn Entertainment

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Is Star Wars Jedi: Survivor an Empire Strikes Back level of sequel? Well, no, but it manages to get extraordinarily close to being one of the best follow-ups in
the entire Star Wars franchise.
</item 197>

<item 198>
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
</item 198>

<item 199>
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
</item 199>

<item 200>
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
</item 200>
=== END ITEM id=271ea0adfecb73b0 ===
