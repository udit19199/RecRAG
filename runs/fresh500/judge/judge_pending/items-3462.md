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

=== ITEM id=d9fb89a1ab163047 ===
Gold sentences and facts:
Sentence 0: Its kid appeal is an echo of a time when playgrounds were alight with elementary school kids describing the antics of Freddy and/or Jason, whether witnessed firsthand or pieced together from rumors.
  Fact 0.0: The work's kid appeal is an echo of a time when playgrounds were alight with elementary school kids
  Fact 0.1: Those kids described the antics of Freddy and/or Jason
  Fact 0.2: The kids' descriptions were either witnessed firsthand or pieced together from rumors
Sentence 1: Moving through the now underground settlement, Link is greeted with suspicion and novelty to the sheltered children who have not seen men before, and he’s treated as a presumed threat for his proximity.
  Fact 1.0: Link moves through the now underground settlement
  Fact 1.1: Link is greeted with suspicion by the sheltered children
  Fact 1.2: Link is greeted with novelty by the sheltered children
  Fact 1.3: The sheltered children have not seen men before
  Fact 1.4: Link is treated as a presumed threat for his proximity

Retrieved items:
<item 1>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I went into Tears of the Kingdom thinking I wouldn’t build much — I’d just follow the story and get through it; I left feeling like a genius engineer, building
all manner of bizarre contraptions (but mostly long bridges) to sail through skies and trundle over mountaintops.

I still catch my breath remembering that first time diving deep into the darkness of the Depths — the amazement I felt upon discovering a whole other world
underneath the one I knew, filled with skeleton horses and gloom-splattered Bokoblins.

And I remember when I realized where Princess Zelda really was… and then, many hours later, learning where she really was.

I never wanted to stop playing Tears of the Kingdom. I did stop, eventually — the year of 2023 in video games has spoiled us all with hearty meals and sweet
desserts — but I never stopped thinking about it. Every now and then, I picked my Switch back up to seek out another Lightroot, or solve another shrine’s
puzzle, until there were none left.
</item 1>

<item 2>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
For users, we don’t want them to be gated from having these custom experiences at their fingertips,” Cherry Park, director of product marketing at Discord, told
Engadget. “In terms of the way we architecture and build it, there are a couple of solutions. Some are easier, some are more difficult, and you're going to see
us experiment with a few of them over the next few quarters.”

Discord promised to share more about its efforts around app portability in the near future. In the meantime, Nitro subscribers will get a chance to test new
features before they become available to the public.

Update, October 20, 2023, 11:20 AM ET: This story has been updated to note that these feature are rolling out in the coming weeks, not this week as the post
originally said. We also removed a mention that Discord would automatically delete potentially sensitive content from strangers. This was originally part of a
briefing we received on the new features, but it was not included in the final release.
</item 2>

<item 3>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
In this way, Meta goes through great lengths to avoid meaningfully complying with COPPA, looking for loopholes to excuse its knowledge of users under the age of
13 and maintain their presence on the Platform.

The other complaints in the lengthy lawsuit have softer edges, such as the argument that use of the platforms contributes to poor body image and that Meta has
failed to take appropriate measures. That’s arguably not as actionable. But the COPPA stuff is far more cut and dry.

“We have evidence that parents are sending notes to them about their kids being on their platform, and they’re not getting any action. I mean, what more should
you need? It shouldn’t even have to get to that point,” Bonta said.

“These social media platforms can do anything they want,” he continued. “They can be operated by a different algorithm, they can have plastic surgery filters or
not have them, they can give you alerts in the middle of the night or during school, or not.
</item 3>

<item 4>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
In Tears of the Kingdom, characters often make jokes emasculating Link. At one stable, a Lurelin refugee laughs at the notion that “a skinny little guy” might
attempt to rescue his village, while a Gerudo pilgrim jokes with Link that he couldn’t possibly be her destined lover. More than one Gerudo remarks on his short
stature, while others reject the notion he may be the famed hero of time because he’s so short. The Great Fairy Mija, however fond of him, describes Link as “a
slim little lad” in what is framed as a backhanded compliment. These comments envelop Hyrule with gendered expectations, much like gendered beauty standards and
social norms do in our own world.

It turns out queer joy was only accepted in the empty, unstructured wilds of a Hyrule beholden to calamity. But in a world that has been filled by side quests
and the new settlements of a monarchy reborn, there is no need for a hero who wears a skirt like a girl.
</item 4>

<item 5>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Or, to give a more mass media example, like Star Wars: Visions, which gives creative leeway to a variety of animators and storytellers to play with the very
basics of what makes Star Wars Star Wars.

Spider-Man 2 doesn’t go quite this far, but where it does go is still satisfyingly slant. Wrinkles to critical characters and plot points will keep even
seasoned Spider-fans on their toes. Moreover, it plays like a dream, with smart additions to combat that enhance the power fantasy of being Spider-Man. Each
Spider-Man now has a full arsenal of special moves and gadgets that complement one another, making even the most basic combat encounter feel like a
choreographed ballet of kicks, thwips, and zaps. The game is beautifully rendered, taking full advantage of the newest PlayStation, with such detailed textures
on each unlockable suit that you’d swear they were real, and ray-traced window after ray-traced window in a loving rendition of New York.
</item 5>

<item 6>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
They choose to do things that maximize the frequency of use of that platform by children, and the duration of that use. They could end all this today if they
wanted, they could easily keep those under 13 from accessing their platform. But they’re not.”

You can read the mostly unredacted complaint here.

(This story has been updated with a comment from Meta.)
</item 6>

<item 7>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
Multiplayer is both a delight and utter chaos. The humanoid characters (Mario, Peach, Toad, etc.) are like M&Ms — they have different exteriors but effectively
play the same. The critters are perfect for players who prefer a little extra help. Nabbit and Yoshi won’t take damage, and the Yoshis have their familiar
tongue attack and floaty jump.

With each Super Mario Bros. on the NES and SNES, Nintendo’s designers learned from the previous entry, cutting what didn’t work, making audacious additions
(there was a time when adding a dinosaur named Yoshi felt like a gimmick!), and gradually accumulating the pieces and tropes that would appear in every game for
the following 30-plus years.

Then, with Super Mario 64, 3D Mario games became the de facto labs for Nintendo’s greatest experimentation: Magical hats! Water guns! Galactic travel! 2D Mario,
conversely, defaulted to a vessel for nostalgia.
</item 7>

<item 8>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
The canister is filled with some kind of liquid that defies science, and when it starts to get released, a strange evil seems to come into the world with it.

This is Carpenter at his most ambitious. While most of this movie is set in just one building, all manner of horror makes its way inside. There are people made
of bugs, horrific zombies, an extradimensional Satan, and things even worse to behold. The entire movie is an onslaught of creepy, skin-crawling images, all
built out of a unique mythology about the relationship between good and evil that underpins the world. And, most importantly, after this parade of horrors seems
to come to an end, Carpenter saves Prince of Darkness’ biggest, weirdest, most dreadful scare for last. —Austen Goslin

Oct. 8: Gravity Falls - Northwest Mansion Mystery

Where to watch: Hulu, Disney Plus (season 2, episode 10)

The more time that has passed since Gravity Falls concluded, the more miraculous it feels in hindsight.
</item 8>

<item 9>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
As the interminable night drags on, with hours morphing into days morphing into weeks morphing into months of penumbral isolation, the child grows more fearful
and feral, resorting to increasingly more desperate acts of disobedience in hopes of rousing their mother from sleep. This effort, however, is ultimately proven
to be in vain.

Heck circles the same rough ideas and themes of Skinamarink to different effect, channeling the vulnerability of a child and the horror of abandonment and
neglect to create an experimental horror experience that demands the audience’s full attention. It’s a fascinating companion to Skinamarink that shows just how
far Ball has come as a director honing in on this particular strain of horror, and makes it all the more intriguing to speculate on what he might conjure up
next. —TE

Oct. 12: Harper’s Island

Where to watch: Available to purchase on Amazon, Apple, and Vudu

In theory, slasher TV should be easier to pull off.
</item 9>

<item 10>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Lovecraft and the anti-consumerist allegories of George A. Romero. The horrors hold up over 50 years after it was first released, and with just the right
combination of inadvertent silliness and legitimate terror, Messiah of Evil is a satisfying watch and an excellent start to a month of horrors. —Toussaint Egan

Oct. 2: Ginger Snaps

Where to watch: Criterion Channel, Shudder, Peacock, Vudu, Tubi, Freevee, Plex

There’s a sizable hole in the monster movie canon: There just aren’t enough good werewolf movies! Ginger Snaps is here to fix that. And if you love Jennifer’s
Body, you’re in for a bloody treat.

Directed by future Orphan Black co-creator John Fawcett, Ginger Snaps is a delightfully gruesome story about two sisters. One of them has gotten her period for
the first time, and is turned into a werewolf shortly after. Things get messy, fast.
</item 10>

<item 11>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
It’s difficult to extrapolate from the 2015 and 2020 numbers to today’s (which, as we have seen from the evidence presented here, will almost certainly not be
the whole story), but Bonta noted that the large figures are presented for impact, not as legal justification.

“The basic premise remains that their social media platforms are used by millions of children under 13. Whether it’s 30 percent, or 20 or 10 percent… any child,
it’s illegal,” he said. “If they were doing it at any time, it violated the law at that time. And we are not confident that they have changed their ways.”

An internal presentation called “2017 Teens Strategic Focus” appears to specifically target kids under 13, noting that children use tablets as early as 3 or 4,
and “Social identity is an Unmet need Ages 5-11.”
</item 11>

<item 12>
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
</item 12>

<item 13>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
[laughs] Adam Conover, who is one of my dear, dear friends and also remains pretty mixed about digital versus traditional entertainment, he’s not sure where he
wants to fall in terms of those those relative opportunities. He’s like, The thing about digital is you create for yourself a jail, and then you have to live in
that jail forever, because your audience wants that from you, again and again and again. Whereas in traditional media, you have a certain amount of seasons, and
maybe you get canceled, then you move on to something else.

I think Brennan and I both are in jail right now. The way in which we’re lucky is we both jailed ourselves inside anthology series.

Mulligan: Yeah.
</item 13>

<item 14>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Resident Evil 3’s remake, as forgettable as it was, still brought the design conceits of the original game, warts and all, to a modern audience. And now we have
Resident Evil 4 — and what a remake it is.

In this reimagined version of the 2005 action-survival-horror game, Capcom has managed to erase many of the blemishes on one of the most beloved games in the
series, if not all time. The remake is full of new flourishes and extra details in each of its three sprawling areas, making it less of a remake and more of a
dramatic reinterpretation. It has also managed to add even more survival elements to the original’s action-centric combat, without sacrificing the camp and
cheese that have made it such an enduring presence throughout the years. A lesser game would have shrunk in the face of such intimidating source material, but
the Resident Evil 4 remake achieved the balancing act in spades. —M.
</item 14>

<item 15>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
This is why it made our list of the best Blu-rays of 2023.

But reader, while I’m one of those sickos who obsesses over video resolution and bitrate, I’ll be honest: You don’t need the fanciest version of Creepshow to
enjoy its comedic chills. In fact, the most aesthetically harmonious format might be a poorly treated VHS tape that recorded the film off TBS in the mid-1990s.

Horror anthologies have most recently been used to condense as much terror into a tiny package, like chugging a shot glass of hot sauce. Creepshow is a
throwback to a softer, more leisurely style of horror — a middle ground between the plodding tinglers of Poe and contemporary slashers.

Plus, Stephen King performs a one-person show as a hillbilly. So like, that should be enough. —Chris Plante

Oct. 4: Pulse

Where to watch: Prime Video

What if technology could be used to communicate with the dead?
</item 15>

<item 16>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
The possessed-animatronics horror video game Five Nights at Freddy’s is less than a decade old, but a movie version has been in the works almost since the game
launched, which seems especially protracted for a development process. Warner Bros. bought the movie rights in 2015, and the project moved over to Blumhouse a
couple of years later. Game creator Scott Cawthon wrote and rewrote the script, while kid-horror filmmakers like Gil Kenan (Monster House) and Chris Columbus
(Gremlins, the first Harry Potter and Percy Jackson movies) signed on and jumped off the project.

Finally, under director Emma Tammi, the film is hitting theaters simultaneously with a Peacock streaming debut. The franchise’s most hardcore fans probably
consider themselves beyond ready to watch the Freddy’s film. But what about everyone else? If you’re not sure, have a look at this handy (and extremely
spoiler-light) Q&A.
</item 16>

<item 17>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
For example, will the survey go to under 13 year olds? Since everyone needs to be at least 13 years old before they create an account, we want to be careful
about sharing findings that come back and point to under 13 year olds being bullied on the platform.”

In 2021, another, studying “child-adult sexual-related content/behavior/interactions” (!) said she was “not includ[ing] younger kids (10-12 yos) in this
research” even though there “are definitely kids this age on IG,” because she was “concerned about risks of disclosure since they aren’t supposed to be on IG at
all.”

Also in 2021, Meta instructed a third-party research company conducting a survey of preteens to remove any information indicating a survey subject was on
Instagram, so the “company won’t be made aware of under 13.”
</item 17>

<item 18>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
But he makes great use of expressive close-ups (often of himself) and shallow focus, with a few creepy It Follows-like shots of blurry figures approaching from
the distance, and a terrifically claustrophobic scene inside an MRI machine. Dalton’s college story, meanwhile, occasionally borders on campus-prank zaniness:
It includes what can only be described as a puke ghost, and there’s one amusing use of the horror movie cliche about the haunted little kid who makes terrifying
drawings of the ghouls only he can see. (Naturally, that kid grows up to become a star pupil in an insufferable freshman art class.)
</item 18>

<item 19>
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
</item 19>

<item 20>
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
</item 20>

<item 21>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And then I’d just wander, collecting ingredients, talking to Great Fairies, imagining the next adventure.

Tears of the Kingdom feels like someone holding my hands very close as they lean in to whisper, with eyes twinkling, “Can I tell you something?” The ride was
wild; I laughed, I cried. And I can’t wait for the next time, when it’s completely different. —M. Myers
</item 21>

<item 22>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
—CP

Oct. 22: Pan’s Labyrinth

Where to watch: Available to purchase on Amazon, Apple, and Vudu

Not just a great horror movie, but one of the Great Movies, Pan’s Labyrinth is among the best examples of a fairy tale for adults. Set during the aftermath of
the Spanish Civil War, Pan’s Labyrinth follows Ofelia (Ivana Baquero) after her pregnant mother takes her to live with her new stepfather, Captain Vidal (Sergi
López) — a fascist Falangista hunting down the republican rebels that are hiding out in the Spanish forest.

In this terrifying time, Ofelia encounters a faun, a mythical creature that claims she is the reincarnated Princess Moanna, daughter of the king of the
underworld. The Faun (Doug Jones) tells her that if she completes three tasks, she can return to the king and queen and live forever as princess of the
underworld.
</item 22>

<item 23>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
If you want curated lists of our favorite media, check out What to Play and What to Watch .

Retellings are compelling because they allow writers to toy with readers’ preconceived notions of how the story “should go,” both in terms of genre conventions
and in terms of plot. We know Little Red Riding Hood will go to her grandmother’s house, where she will find that her grandmother has been eaten by a wolf, just
as we know Spider-Man will be bitten by a radioactive spider. The fun, both for the author and the reader, comes in deviating from those norms — in finding new
ways to tell old tales.

With Marvel’s Spider-Man 2, Insomniac Games attempts something similar.

Mainstream Spider-Man stories are increasingly Spider-Men stories, and Spider-Man 2, the third Spidey game from Insomniac, is no different.
</item 23>

<item 24>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
From there, things get really strange.

Shot on 35mm, A Wounded Fawn is a gorgeous movie to behold, even before the action truly starts. Once it does, be prepared for a descent into the
phantasmagoric, with jaw-dropping visuals, eerie practical effects, and a heavy dose of Aeschylus’ Eumenides.

With fantastic performances from Sarah Lind (Jakob’s Wife) and Dropout veteran Josh Ruben (Werewolves Within) in an unsettlingly off-type role, A Wounded Fawn
is a bold new entry into the serial killer movie canon. —PV

Oct. 19: The Hole in the Ground

Where to watch: Max

Few horror tropes get as much mileage as the image of the unnatural child. Likely that’s because the idea that kids should be innocent and cheerful is baked
into so many human cultures that a child acting spooky and inhuman is a terrific cross-cultural recipe for horror. But an effective creepy-kid movie requires a
spectacular creepy kid performer.
</item 24>

<item 25>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Many would say the writing is on the wall for Twitch, after endless headlines about losing top talent, poor management, bad platform policies, and creator
burnout. But the idea that Twitch has lost its way after an ostensible golden era is an easy narrative that misses something much starker. If Twitch is in
trouble in 2023, it’s not because things have gotten worse. Everything you’re seeing is the natural progression of an unsustainable system. The prognosis has
always been terminal; we’ve just refused to see it because it’s been profitable.

It didn’t take long for publishers to see that Twitch could make or break a game. Around 2018, Twitch and its personalities turned Fortnite into a juggernaut so
powerful, much of the gaming industry started molding itself in its image. While an approachable aesthetic and surprising gameplay made for good viewing, what
kept Fortnite from being a mere fad was the model. Before, content expansions and adjustments could take months, if not years, to hit, and you might have to
shell out money to see any of it.
</item 25>

<item 26>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Can you enjoy Five Nights at Freddy’s if you haven’t played the games?

At a Blumhouse panel for the recent New York Comic Con, producer Jason Blum explained that he thinks a lot of adaptations — books, comics, and games alike —
falter when creators try to simultaneously please hardcore fans and remain accessible to new audiences. According to Blum, his company finally cracked Five
Nights at Freddy’s by deciding not to make it with new audiences in mind. In other words, they ultimately decided to just please the fans.

It was a clear applause-bait line at a convention filled to the brim with, yes, fans. But that doesn’t mean the movie is hard to follow. It starts from scratch,
mimicking the premise of the first game: A guy named Mike (Josh Hutcherson) is hired as overnight security guard for an abandoned Chuck E. Cheese-style arcade
restaurant, and encounters some animatronics with strange and eerie origins. There’s no comics-style backstory that demands pre-movie study.
</item 26>

<item 27>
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
</item 27>

<item 28>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Dead Boy Detectives

In spite of a series of cancellations and shake-ups at Max, Neil Gaiman confirmed in January 2023 that the streamer’s Sandman comics spinoff Dead Boy Detectives
was actively in production. But that February, the news broke that Max had sold the series to Netflix, because it doesn’t fit with James Gunn’s plans for Warner
Bros. DC content. The series is based on a pair of ghost boys, Charles Rowland and Edwin Paine, who were introduced in Sandman’s Season of Mists storyline and
later got their own 2001 comics miniseries. They also turned up in season 3 of Max’s Doom Patrol series.
</item 28>

<item 29>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
The change transforms queer materials into something more like cultural tchotchkes, further denying the queer subtext of trans masculinity and furthering the
sense of Orientalism pervading the Gerudo.

Tears of the Kingdom does introduce new armor sets that can play with expression, but none are explicitly feminine. Most are Zonai in origin, a fictional
ancient culture that borrows heavily from pan-Mesoamerican and Egyptian imagery. As such, it’s hard to read their skirts and body paint as feminine when these
were features of masculine presentation to their cultures. I guess there is the one-off Cece’s Hat, designed by a Hylian in Hateno, but it lacks a matching set
of top and bottoms. So, there’s nothing really replacing the gender nonconformity that the vai armor introduced in Breath of the Wild. But this would perhaps be
less notable if Link’s gender presentation wasn’t so ridiculed across Hyrule.

What pervades the land in place of calamity is not the evil of Ganon, but of gender deviance.
</item 29>

<item 30>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
Tears of the Kingdom presents a Hyrule where the Triforce rests not in the trinity of the spiritual aspects of Power, Courage, and Wisdom, but instead in the
gender binary.
</item 30>

<item 31>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The best games this year told their stories in interesting ways, be it ignoring your superpowers to bike through your old neighborhood in Queens, a musical
number, or fractured memories hidden in a puddle. But Baldur’s Gate 3 takes experimental storytelling to another level. Every choice and every new direction is
a simple success, fail, or crit away. One roll of the dice after another can take you all the way from a crashed Nautiloid to the city of Baldur’s Gate itself.

In a year filled with beautiful stories and powerful moments, it’s the spinning whir of Baldur’s Gate 3’s d20 that defined video game storytelling in 2023. —RG

1. The Legend of Zelda: Tears of the Kingdom

Developer: Nintendo EPD

Where to play: Nintendo Switch

Princess Zelda is missing. Ganondorf has returned, somehow, and he’s really hot. So an age-old hero in a green tunic has to step in.
</item 31>

<item 32>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
As we donned Samus’ suit and explored strange planets, aggressive alien lifeforms could now get right in our faces, forcing us to dodge, strafe, and roll (in
morph ball form, naturally) using all three dimensions. No longer would we sit back and watch as Samus dipped her toe into a pool of lava; in first-person, as
molten fire spread over our visor, we’d really feel the pressure to find that Varia Suit upgrade. And perhaps most importantly, from behind Samus’ visor, we
gained the ability to scan our enemies and environment, collecting and translating logs from the long-dead Chozo aliens who once inhabited these now-hostile
places.

The world of Prime is harsh and unrelenting. (Save points will, at times, be quite far from one another.) But it’s worth buckling down and pushing through the
pain points to discover this world’s secrets. —M. Myers

18.
</item 32>

<item 33>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
The friendly little flowers scattered across each level will even shout words of encouragement or funny quips as you run by. But the impressive part is that,
even in a relatively straightforward platformer like this, there’s a sense of community that makes this world feel more lived in than a lot of epic RPGs.

You’ll find a number of familiar baddies along with some new foes across an incredible range of environments and levels. Wonder features six main worlds each
with a distinctive theme. But within those, you’ll still run into reimagined haunted houses, pirate ships, underwater stages and more. One twist for this game
is the addition of badges, which are earned by completing specific levels and some may even be required to find secrets or reveal alternate exits. Some allow
you to jump farther or float, while others make extra coins appear. There are even protective badges, like the one that automatically saves you if you fall into
lava or poison.
</item 33>

<item 34>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
—PV

Oct. 11: Heck

Where to watch: YouTube

Skinamarink has proven to be one of the most polarizing horror releases of 2023. Kyle Edward Ball’s feature debut about two children trapped alone inside their
home by a malevolent entity eschews the formal conventions of traditional cinematography and plot, consisting instead of a series of canted-angle shots of dark
hallways and yawning darkness that forces the audience to ruminate on the horrors that lay therein. Personally, I vibed with it heavily, and so it should come
as no surprise that I quite enjoyed Ball’s 2020 short film Heck as well.

Conceived as a “proof of concept” for Skinamarink, the short is told from the perspective of a young child who wakes in the dead of night to the blaring sound
of their mother’s television set. With their mother seemingly nowhere to be found, the child is left to their own devices, with no means of either leaving the
house or calling for help.
</item 34>

<item 35>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Within all that were families, often two or three generations, sharing in a mutual love of Pokémon.

The results speak for themselves. In recent years The Pokémon Company has recorded record profits and revenue, while the games, anime, and TCG are more popular
than ever, with both new mainline Switch entries selling over 20 million copies. The phenomenon of growing out of Pokémon is no longer a concern. Even if young
kids stop playing the video games as they grow, that doesn’t mean they won’t still engage with this world via other means. Nor does it mean they won’t introduce
their own children to the series in the future.

PokéTsume is a series that’s only possible because of a reinvention of what Pokémon can be. While, in reality, it’s a mostly light, inoffensive promotional tool
to sell games (it’s no coincidence the second episode has a scene of a young kid playing the latest entries in the series on his Nintendo Switch), it represents
everything the franchise has aimed to be in recent years.
</item 35>

<item 36>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
And a total Five Nights novice might even prefer the sillier, shorter Cage version.
</item 36>

<item 37>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
But an effective creepy-kid movie requires a spectacular creepy kid performer. James Quinn Markey fully delivers in The Hole in the Ground, the debut feature of
Evil Dead Rise director Lee Cronin. But the movie isn’t just about a scary child — it’s about all the psychological baggage involved in dealing with one.

Seána Kerslake stars as Sarah, a woman recently moved to the Irish countryside with her young son, Chris (Markey). After an unnerving incident, she starts to
believe Chris has been replaced by an inhuman doppelgänger. There’s plenty of evidence that it’s true, at least for the audience. But an erratic, violent local
woman who also believes her son was replaced serves as a warning for Sarah, both about how she can expect the community to dismiss her anxieties, and more
potently, as a dark mirror of her fears, a suggestion that she might just be losing her mind.
</item 37>

<item 38>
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
</item 38>

<item 39>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
Since they’re meant for both experienced gamers and children who might be new to the franchise, they often locked more challenging levels behind the story’s
completion. This meant the beginning of the game could be a slog as you rushed through easier levels to get to the more challenging bits. But with the addition
of difficulty ratings and hidden paths that lead to 5-star levels long before you finish the game, there isn’t the same rush to get to the “good stuff.” And I
should say that 4- and particularly 5-star levels are balanced just right. Completing one feels like a rewarding challenge, without crossing over into
punishing.

I do have some very minor complaints about things like mummy enemies (pulling their wraps feels a bit tedious) and I fear the Elephant Suit might be a bit
overpowered in comparison to the Drill Hat. The 5-star levels and rhythm stages are also so good I wish there were more of them, I just can’t get enough.
</item 39>

<item 40>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
It’s an idea that dates as far back as the spiritualism movement of the late 19th century, and one that takes on a frightening and fascinating dimension in
Kiyoshi Kurosawa’s post-Y2K horror-thriller Pulse.

Alternating between two storylines, Kurosawa’s film follows a group of young adults and university students as a rash of inexplicable disappearances and
suicides occurs around Tokyo. As the protagonists investigate further, they slowly uncover a shocking revelation: The souls of the dead are spilling over into
the mortal world and ensnaring their unsuspecting prey through the very infrastructure of the internet. By the time they realize this, however, it’s too late;
the unearthly contagion has taken on a life of its own, and the only way to survive is cling to what few connections they have left.
</item 40>

<item 41>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
Many players have celebrated The Legend of Zelda: Breath of the Wild for the space it made to find queer expression in Hyrule. Its story provided just enough
possibility space for players to explore in ways that did not conform to its developers’ intent. But stepping into Hyrule Field again in Tears of the Kingdom, I
felt much more constrained.

Players have been looking for gender in this generation’s iteration of Link since before Breath of the Wild released. Donning his tunic’s now iconic champion
blue, Link’s androgyny in the game’s very first teaser trailer back in 2014 stirred mainstream audiences to scrutinize the player character’s presumed gender.
And as early as that had come into question, so too did the character’s entire identity. The idea of a female Hero of Time simmered. And if the character shown
wasn’t Link, then maybe it was a playable Zelda.
</item 41>

<item 42>
VTubers have reached their inevitable conclusion (Polygon, 2023-10-19T16:01:50+00:00)
Brands, too: Remember the Tony the Tiger VTuber in August of 2022?

Many creators that jumped on the trend have since stopped using their avatars, but at the start of the COVID-19 pandemic, there was a large increase in VTubers
on Twitch and other streaming platforms, like YouTube, as models and equipment became more accessible to the general public. Twitch has since gone on to
highlight a wide variety of VTubers through its VTuber Takeover promotion, which most recently ran in August. Twitch also reported that VTubing-related content
on the platform shot up by some 350% between January and August 2022. Despite this, some have argued that the VTubing bubble has all but burst.

Polygon is celebrating TwitchCon 2023 with a package of stories covering streaming trends and news from the show. Check it out!

“I do feel that VTubing has become less novel as the market has become more saturated,” says a streamer with agency Nijisanji who is not approved to speak
publicly.
</item 42>

<item 43>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
In the presence of imminent horror, our first instinct is to scramble for answers and, in the absence of any to be found, our second instinct is to search for a
means of escape. Through a captivating lead performance and deft sound design, Egan delivers a gripping horror story in just under 10 minutes. —TE

Oct. 26: The Texas Chainsaw Massacre 2

Where to watch: Max

The Texas Chain Saw Massacre is a nauseating smoothie of rural horror, outré indie experimentation, and wannabe snuff film. Its murders aren’t real, but you’d
be forgiven for being convinced the film’s actors are in genuine trouble; from the budget film stock to the filthy sets, it all feels… off. The result is not
just a great horror flick, but a monumental work that originated many tropes of its genre and, most recently, earned a coveted spot in the Sight and Sound list
of the greatest films of all time.

The Texas Chainsaw Massacre 2 is nothing like that.
</item 43>

<item 44>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
This is a story, broken into pieces, we learn. One that ended badly before. One that will likely end badly again. Will you still put it together?

Alan Wake 2 is full of words but few are in order. It is set in places of confused geography, full of people who don’t quite belong, in rooms that might be
different each time you enter them. Alan Wake 2 is wrong, and you must make it right, if you can.

Remedy Entertainment’s assured masterpiece is less about stories and more about dreams — the way they can slip from frightening to absurd at a moment’s notice,
about how we can get lost in them, learning from our experiences or succumbing to insecurities. How video games can mimic their shape, or lack thereof.

It is about repetition, and the way we find meaning in stories and people and places by returning to them over and over, wondering if we changed or they did.
</item 44>

<item 45>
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
</item 45>

<item 46>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Things get messy, fast.

Ginger Snaps doesn’t just do a great job filling in the werewolf canon. It’s a grisly body horror story placed onto an effective puberty allegory, with a
compelling central sister relationship. If you’ve ever watched something like Sam Raimi’s Spider-Man and thought, This is great and surprisingly gooey, but give
me stories like this about teen girls, then Ginger Snaps is for you.

The movie has amassed a dedicated cult following in the years since its release. You’re next up to join the ranks — see you at the next full moon! —Pete Volk

Oct. 3: Creepshow

Where to watch: Kanopy

The new Creepshow home video release — presented in vibrant 4K UHD Blu-ray — is the best way to revisit this horror anthology classic. You can see individual
bubbles in the foam of the ocean as it slowly drowns Ted Danson. This is why it made our list of the best Blu-rays of 2023.
</item 46>

<item 47>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
Fortnite is the latest game to entice players with a portal to the past From Fortnite and WoW to Zelda and Mario, gaming is all about nostalgia right now

There’s a massive appetite for nostalgia in entertainment right now, and one of gaming’s cultural juggernauts wants to cash in.

Fortnite maker Epic Games announced Friday that the game’s next season would return to its original map from the multiplayer shooter’s very earliest days. Epic
teased the return “back to Chapter 1” on its X account, but hinted that some more modern in-game mobility perks like sprinting would stick around even as the
game turns the clock back come November 3. From the “Ws” in the replies, Fortnite’s community sounds very on board with the news.

Sprint (or Mantle, your choice) back to Chapter 1….see you soon 11.3.2023.
</item 47>

<item 48>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
One of the Miles-specific side quests involves learning about the artistic history of Harlem, and it entwines the real-life histories of Josephine Baker,
Langston Hughes, and Charlie Parker with the fictional history of SHIELD and other Marvel properties. An early mission shows off Insomniac’s technical chops
with a section that cleverly borrows a trick from Ratchet & Clank: Rift Apart. Of the two Spider-Mans, it’s Miles who feels more alive with the possibility to
break free of expectation and canon.

[Ed. note: Spoilers follow for Spider-Man: Across the Spider-Verse.]

The recent Spider-Man: Across the Spider-Verse has an obsession with “canon events,” pivotal moments in a Spider-Man’s life that the film’s villain, Spider-Man
2099, is dedicated to maintaining across the multiverse.
</item 48>

<item 49>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
So an age-old hero in a green tunic has to step in. We all know the beats — how could you possibly make that into anything new?

Tears of the Kingdom definitely didn’t seem like it was poised to make that happen: a sequel to one of the most popular Zelda games ever made, originally
conceived as DLC, and built on the same map. Yet, it is something else entirely. It’s not just that Breath of the Wild was a rough draft for Tears of the
Kingdom — it’s that the entire Zelda series was a collection of stepping stones that led in winding, influential pathways to this wacky, wonderful, and
thoroughly new world of Hyrule.

I mean, Ultrahand alone. Just absolutely slathering pieces of wood in what amounts to magical Gorilla Glue and watching in wonder as the game’s physics engine
roars to life in response.
</item 49>

<item 50>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct. 20 on PlayStation 5. The game was reviewed using a pre-release download code provided by Sony Interactive
Entertainment. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 50>

<item 51>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
This has to be in all ages. So we started with the notion that this is going to be a platform for six-year-olds and 60-year-olds. The most recent earnings
report, we shared that 17 through 24 is the fastest-growing segment on the platform, growing I think north of 33 percent year on year. So we’ve actually stopped
using the term “aging up” right now. We have a very substantial over-17 user base. The thing you were experiencing is we have started allowing our creators,
when you’re validated with your photo ID and we know for sure you’re 17, to start easing into some of those more mature experiences that you might consider kind
of grown-up experience.

I’ve seen some trailers, like there was one you guys showed at RDC a couple of weeks ago that looked like Grand Theft Auto in Roblox. I mean, the graphics were
very impressive.
</item 51>

<item 52>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Peter’s plot involves a retelling of the Venom origin story, with beats that will be recognizable to those even passingly familiar with the Spider-Man mythos.
If Spider-Man 2 is a game of retellings, Peter’s story clings most closely to the canon. If you’ve seen Sam Raimi’s Spider-Man 3, you’ll know the gist of what
to expect when the symbiote finds its way to Peter. It isn’t until the late game that Peter’s story starts pushing more strongly against our canonical memories
and into something more unique to Insomniac.

Miles’ story takes more liberties. Hailey Cooper, Miles’ love interest from his solo game, returns here, taking more of an MJ-esque role and carving out her own
identity separate from Miles’. American Sign Language is featured heavily throughout Miles’ missions because of Hailey’s presence, feeling as natural and
integral to the story as anything from the canon.
</item 52>

<item 53>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
If you love the Wolfenstein games or Call of Duty’s Zombies mode, or B-movies with A-movie production, this one is for you. —PV

Oct. 25: Curve

Where to watch: YouTube

Tim Egan’s 2016 horror short inspires the same visceral physical response as watching an episode of Squid Game. A young woman wakes to discover her twisted body
perched precariously on the slope of a strange cliff overlooking a bottomless pit. Her hands caked with blood, the woman attempts to inch herself away from the
pit, each desperate motion teetering on the cusp of survival and oblivion. Will she be able to escape where so many others have failed?

Curve works as a horror short because it leaves so much to the imagination. We don’t know who this woman is, how she ended up in this situation, or what the
purpose of this place even is.
</item 53>

<item 54>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
Burrow’s End is a really fun season of Dimension 20. And I say fun because Aabria’s taking us to this wonderful Secret of NIMH, Watership Down — there’s a
certain subgenre. And we find in Dimension 20 that we have our most success when we get specific. It’s not just fantasy, it’s Game of Thrones meets Candyland.
It’s not just a mystery, it’s noir, or it’s Agatha Christie — which is actually two of the Side Quest seasons we’ve done, one of which Sam was a player in. It’s
about getting specific with the comparisons that you’re reaching out to and where you’re drawing inspiration from.

“Cute little critters” is a quite broad, fantastical storytelling genre — within that there’s a subgenre of perhaps the darkest and most grim stories ever told.
</item 54>

<item 55>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
The Boy and the Heron, for all its fantastical realms and magical happenings, follows the same ethos, constantly grounding itself in the feel of Miyazaki’s
style and knack for characters drawn into strange worlds. This time it’s 11-year-old Mahito, who’s bored and miserable after moving to the country following his
mother’s death in a World War II bombing. His grief has a touch familiar to those who have lived with it: bland and isolating. But the touch of Miyazaki’s work
is always deeper, and it’s not too long before an errant heron proves the veil between Mahito and his more vivid dream world is much thinner than he knew.

But no matter which side of the fantastic we’re on, The Boy and the Heron makes the texture of the world feel enthralling. Little details — a bandage loosening
in water or a granny’s gait — weave together, building a world that feels at once like anything Studio Ghibli has made and wholly its own.
</item 55>

<item 56>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 56>

<item 57>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
This incredibly dark and squirmy movie is much quieter and more internal than Evil Dead Rise, but it sure puts the screws to the audience, especially as it
builds to an unforgettable, horrifying climax. —TR

Oct. 20: Silent Hill

Where to watch: Peacock

The mid-2000s were a no man’s land for horror movies. By 2006, we were four years out from the blockbuster prestige of Gore Verbinski’s The Ring and the
J-horror import boom that followed it in America, and only just beginning to transition into the Saw-dominated years of “realistic” horror. More importantly, we
were still almost a decade away from the arthouse horror boom that would kick off closer to 2014 with films like It Follows. This was exactly the environment
Silent Hill was released into, and it deserved so much better.

The movie follows Rose, whose daughter, Sharon, is plagued with awful episodes of sleepwalking and nightmares about the mysterious abandoned town of Silent
Hill.
</item 57>

<item 58>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
Competition is stiff though, more so now that Nintendo just casually dropped Super Mario Bros. Wonder, the first two-dimensional side-scrolling Mario game in
more than a decade — another portal to the past given its departure from a long string of recent 3D Super Mario titles.

Square Enix was so confident in its remake of the 1997 Japanese roleplaying mega-hit Final Fantasy VII that the reimagined version of the game comprises three
standalone full-length games, each spaced a few years apart.

World of Warcraft paved the way

Fortnite’s experiment to bring players back into the fold by relaunching an original version of the game will be interesting to watch, but it isn’t a first.
World of Warcraft, the fantasy roleplaying game once synonymous with online gaming, did something similar just a few years ago. Blizzard Entertainment, which
developed the massively multiplayer online game (MMO), launched World of Warcraft Classic back in 2019, even as a modern version of the game remained online and
playable.
</item 58>

<item 59>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
To survive after the Wii U, Nintendo had to bring together its console and handheld designers and create something unlike anything on the market, without
sacrificing what had gotten the company to that point. As the sun sets on the Switch, after an unprecedented run of success, along with arguably the best
entries in many of the company’s biggest franchises, we get Super Mario Bros. Wonder.

Like the Switch itself, Wonder is a collision between the traditional and the new. A game that’s the same as it ever was and nothing like Mario has ever been.

Super Mario Bros. Wonder will be released Oct. 20 on Nintendo Switch. The game was reviewed on Nintendo Switch using a pre-release download code provided by
Nintendo. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 59>

<item 60>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
This will be the first appearance of WildStorm canon in live-action film.

Supergirl: Woman of Tomorrow

Just as Superman: Legacy is meant to present a new view of Superman for the DCU, Woman of Tomorrow is being billed as “a science fiction adventure” that
“presents a Supergirl viewers are not used to seeing.” The movie will be based on Tom King’s celebrated Supergirl comics, and will presumably not touch on
anything from the six-year run of Supergirl on The CW starring ​​Melissa Benoist.

Swamp Thing

The recent appearance of Man-Thing in Marvel’s black-and-white special Werewolf by Night suggested there can be space for mainstream superhero comics’
occasional forays into EC Comics-style “weird horror” territory. But it’ll be a while before we get to see what that looks like on the DC side.
</item 60>

<item 61>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Kuroneko centers on the story of two women, a mother and her daughter-in-law, who are raped and murdered by a wandering band of samurai who set fire to their
family home. Haunted by vengeance, their spirits forge a pact with the demons of the underworld, resurrecting them in exchange for the death of any samurai
unfortunate enough to cross their paths. As the death toll rises, a young samurai is enlisted to fend off the wayward spirits once and for all, unaware of
either the origins behind their malice or their tragic connection to his own past.

Kiyomi Kuroda’s cinematography in Kuroneko is a master class in minimalism, employing an intense contrast of light and shadow to produce sequences that feel
downright otherworldly to behold.
</item 61>

<item 62>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
Women of all races (and the apparently genderless Gorons) are welcome in Gerudo Town, while men are prevented from entering by armed guard. In Breath of the
Wild, many still try their luck, with several characters’ whole personalities being a one-note joke about how it’s funny to watch men chase after women when
they wish to be left alone. But the Gerudo do not themselves police gender. Vilia, who can be read as a trans woman, is said to be welcomed in the city, and
Link is welcomed in when he dons their attire. He seems comfortable, if bashful, when he first puts on the clothes. Moreover, when Link reveals himself at the
city’s health-replenishing spa, the innkeeper Romah implores him to relax. “We’re all vai here,” she assures, using the fictional language’s word for “woman.”
Many more compliment Link’s appearance in strictly feminine terms.
</item 62>

<item 63>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Like many folk tales before they’re sterilized by pop culture, Pan’s Labyrinth is a fairy tale full of menace, danger, and horror — but also hope. It is both a
refuge from a turbulent time and an attempt to understand it, a parable that becomes timeless in its specificity with new meaning to discover every time it’s
revisited. Widely considered to be writer-director Guillermo del Toro’s magnum opus, it shows the director operating at the peak of his powers, with lavish
production design, evocative colors, and naturalistic performances juxtaposed with quiet, dangerous magic.

But what makes it a great film is astonishingly simple. Some movies endeavor to make sure you understand them. The best ones help you understand yourself. Pan’s
Labyrinth, in the end, wants to know what kind of person you are by the time the credits roll. —Joshua Rivera

Oct.
</item 63>

<item 64>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
There’s no comics-style backstory that demands pre-movie study.

Still, complete newcomers checking out the movie to see what the fuss is about may be confused for other reasons. The movie’s backstory is parceled out
awkwardly, in ways that are sometimes confusing. Characters’ decisions don’t always make sense. And there’s as much family melodrama as thrill-ride scares.
There isn’t much you can do about it except assure yourself that any confusion you experience in watching it isn’t just you. The movie is kind of weird, and not
because of some missing fan-only information that unlocks all its inconsistencies. The for-the-fans vibe Blum described applies more to whether the average
person will care about this story, not whether they can understand it.

Will Five Nights at Freddy’s experts enjoy the movie more?

Longtime fans hungering for an exploration or expansion of the game series’ continuing mythology should prepare themselves to see something more simplified.
</item 64>

<item 65>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
There’s also communication where grandma and grandpa are sitting at the kitchen table, and I think AR starts to support that vision of some people are on VR
devices, some people are on AR devices. You can either put grandma and grandpa in the chair, or you can go to the favorite family destination. So I think it’s
very interesting.

We’re going to have time for Q&A in a few minutes, so get your questions ready. We’ll have time for three or four questions.

You and I, a few months ago when we did the interview for Decoder, we talked a lot about AI and this kind of analogy to... I don’t know if people have seen the
last season of Westworld. The main character has this job where she just goes in and talks to a computer and creates virtual worlds as a narrator. And you said
you see that happening on Roblox in the not-too-distant future. You all talked a little bit more about this at RDC a couple of weeks ago.
</item 65>

<item 66>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
A serious Twitch streamer who goes live daily or logs a full workday during their schedule will typically play much, much more than the people who are watching
them. Twitch streamers can’t stop; a mere two-day pause might mean losing thousands of paying subscribers. There’s a big incentive to keep up with live-service
updates as well. There’s some FOMO involved; while certain events with special prizes happen yearly, other big occasions, like season finales, only happen once.
But the numbers don’t lie: Your viewership will definitely be impacted by new patches that float the game in question to Twitch’s front page.

“Multiplayer games will start decreasing in viewership after the first week as the launch hype dies down and then it’s a question of how good the game is
perceived to be that will determine its long term fate,” says StreamElements’ public relations director Chase. “With those in for the long haul, viewership
tends to plateau and then spike when new content and patches are released or if it is supported by competitive events.”
</item 66>

<item 67>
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
</item 67>

<item 68>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
As for our heroes, Miles and Peter return from their individual outings for a dramatic team-up. Their two stories are threaded together, allowing for randomized
encounters where Peter might show up while you’re playing as Miles (or vice versa), with the two of you tag-teaming a random criminal and slamming them into the
ground in what feels like the world’s least fair fight. And yes, they do the Spider-Man-pointing-at-Spider-Man meme in-game. And yes, it is charming the first
time (though maybe less so the second). The main story sometimes swaps Spider-Mans mid-mission, as in the dramatic opening sequence where Sandman coats the city
in dust as Peter and Miles rush to help firefighters and first responders, with eerie echoes of 9/11. Side missions often allow either Spider-Man to tackle
them, but the main story beats require one or the other, as each hero is allowed his full particularity as a singular Spider-Man.
</item 68>

<item 69>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
gang. Scooby, Shaggy, Fred, Velma, and Daphne set off in the Mystery Machine to the remote woods of Casper County. The movie is filmed in the same documentary
style that The Blair Witch Project made iconic, and mostly inserts the gang into live-action locations like real woods or a real town where they interview
locals.

The project was originally created as a bumper to bookend segments of a 1999 Scooby-Doo marathon (just a few months after the movie it was based on was
released), but after Cartoon Network saw what the creators put together, it wisely decided to re-air the short segments end-to-end as a movie.

The Scooby-Doo Project not only stands alongside the original Blair Witch as an impressive and loving parody, but also as a similarly unnerving found-footage
horror movie.
</item 69>

<item 70>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
#FortniteOG pic.twitter.com/4LnTksppRp — Fortnite (@FortniteGame) October 27, 2023

Epic’s re-launch of Chapter 1 comes with more fanfare than your average Fortnite season. Ninja, aka Tyler Blevins, one of the first streaming superstars and
still among the most popular, promoted the new content by showcasing a giant replica of one of the game’s iconic Durr Burgers in his backyard. Other classic
Fortnite streaming stars got the same treatment.
</item 70>

<item 71>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Again, every kid is different, but generally speaking, that 12 or 13 age cutoff is probably about right.

Wasn’t there already a horror movie about evil animatronics?

Yes! Five Nights at Freddy’s took so long to get the movie treatment that it was actually lapped by a spirited knockoff. Willy’s Wonderland doesn’t have nearly
so much lore as the FNAF games, but its premise is basically One Night at Cage’s, with Nicolas Cage playing a man hired to serve as an overnight janitor at a
haunted Chuck E. Cheese-type location. As expected, the interesting element of the movie is Cage’s performance — especially because it’s entirely dialogue-free,
muting one of Cage’s most distinctive features as an actor.

The novelty isn’t quite enough for Willy’s Wonderland to reach the upper echelon of Cage’s last decade, but hardcore fans of either the actor or the concept
might enjoy the strange combination of a unique movie-star brand with an off-brand version of the famous game series.
</item 71>

<item 72>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Your time is precious, and your options are endless. The good news: We watch it all so you don’t have to. Polygon’s What to Watch highlights the best, the
funniest, the scariest, and the most exciting in movies, TV, and everything in between. Stop scrolling, start watching!

If there’s one thing we love here at Polygon, it’s the Halloween season.

We cover horror year-round, whether it’s the best horror movies you can stream at home or the best horror movies on Netflix, and generally, we have our finger
on the undead pulse of the newest and ghastliest releases in horror. We even have a list of the best horror movies of the year (ranked by scariness, of course).

Even still, Halloween is an especially spooky time of year, and it warrants special attention and celebration.
</item 72>

<item 73>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
While his developers imagine Link as a blank slate for players of all identities, Sarah Stang contends that Link’s gender expression has never been incorporated
into that vision. “Though featuring an androgynous protagonist can be viewed as progressive in a Western context,” she argues, “Link’s design fits in with
Japanese cultural preferences and was therefore not an overly risky choice for Nintendo.”

Breath of the Wild’s gender trouble continued closer to release, as a series of leaked screenshots revealed Link’s encounter with the character Vilia outside of
Gerudo Town, the all-female city in Hyrule’s desert. The screenshots suggested a transphobic punchline about crossdressing, and the game would deliver on the
joke (the quest being a necessary step to completing the game’s true ending). But when the game was released weeks later, players went on to find queer
expression and even joy in the wilds of Hyrule. A crossdressing Link was genuinely embraced among artists, cosplayers, and authors of fan fiction, and queer
expressions were captured in poetry, art and prose.
</item 73>

<item 74>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
For a series ostensibly aimed at young children, it’s kind of wild just how scary “Northwest Mansion Mystery” gets, with taxidermy animals bleeding from their
mouths, flaming skeletal lumberjacks, and hapless partygoers being petrified into screaming wooden statues. It’s a blast, and a solid stand-alone episode to
introduce new audiences to the all the spooky (and “spoopy”) delights Gravity Falls has to offer. —TE

Oct. 9: The Scooby-Doo Project

Where to watch: YouTube

Scooby-Doo got extremely dark for a few years in the early 2000s, which also happened to be the best years of the series since its heyday in the 1970s. But
while movies like The Witch’s Ghost and Zombie Island are absolutely excellent (and still hold up), among the most interesting hidden gems of the series is The
Scooby-Doo Project.

Like its name implies, this was a parody of The Blair Witch Project that stars the Mystery Inc. gang.
</item 74>

<item 75>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Alex Hirsch’s paranormal comedy show about 12-year-old twins Dipper and Mabel, who solve supernatural mysteries in their great-uncle’s home in rural Oregon, is
the perfect entry point for young horror-loving audiences. It’s a pastiche of The X-Files, Twin Peaks, and Adventure Time all rolled into one, with the
freewheeling, funloving spirit of a summer vacation. There’s tons of fantastic episodes to choose from, but if you’re looking for an especially spooky one to
get in the Halloween spirit, you can’t go wrong with “Northwest Mansion Mystery.”

A ghost has taken up residence in the mansion estate of the wealthiest family in Gravity Falls on the eve of their annual party, and Dipper has been enlisted to
exorcize it. Upon arriving at the mansion, Dipper and popular girl Pacifica Northwest uncover a dark family secret that’s been buried for generations, one that
threatens to not only tarnish the family’s reputation, but engulf the entire town.
</item 75>

<item 76>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
And if the character shown wasn’t Link, then maybe it was a playable Zelda.

Nintendo would eventually address the speculation: Zelda producer Eiji Aonuma said that nothing so revolutionary as a woman was in the works, explaining that
changing Link’s gender would “mess with the balance of the Triforce,” while focusing instead on Zelda as a playable female character would leave Link with
nothing to do. “If we have princess Zelda as the main character who fights,” Aonuma asked, “then what is Link going to do?”

These assumptions and their casual misogyny reveal that particular kinds of gender are a priori to the very land and cosmos of Hyrule — that the Triforce both
represents and enshrines the subordination of women to men in the kingdom’s religion, and that courage and power must only be an essential trait of men. Many
fans have been disappointed in Zelda’s continued sidelining, while the developer has been content to give Zelda little to do in her eponymous games.
</item 76>

<item 77>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
Other classic Fortnite streaming stars got the same treatment.

Woke up to find the OG Fortnite is coming back November 3rd AND THERES A BURGER IN MY BACKYARD https://t.co/QC3Dpr8MTr lets talk about it
pic.twitter.com/E855hGHBoN — Ninja (@Ninja) October 27, 2023

THERE IS NO WAY FORTNITE SENT ME THIS 🤣@FortniteGame pic.twitter.com/TmBvevl8aQ — timthetatman👑 (@timthetatman) October 27, 2023

For the uninitiated, Fortnite is a battle royale-style third-person shooter where 100 players swarm a massive but shrinking virtual island with the goal of
being the last man standing. In the process they generally engage in myriad well-animated virtual antics as the game has become wackier and more elaborate over
time, all while dressed in custom skins you earn by playing or purchase in Epic’s lucrative virtual swag shop.
</item 77>

<item 78>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
New versions overwrite old versions, making original games inaccessible,” Harper said.

“World of Warcraft will be 19 years old in November, and practically every feature and zone the game launched with has been remade in the years since…. It’s a
ship of Theseus.”

Much like the revolutions of a giant oversized hamster hurtling down from Fortnite’s rave cave, gaming’s nostalgia cycles are speeding up, with relaunches and
remakes coming on quick. World of Warcraft Classic recreated a 15-year-old version of the game, but Fortnite’s own blast from the past seeks to capture the
magic of a relatively very recently bygone era.

“Nostalgia sells, but it only sells because there’s demand. Gamers want to go back and revisit their favorite games as they originally were, and I think
developers who re-release games are developers who pay attention to their communities,” Harper said.

“Sure, there’s a cynical side to this: game companies are in it to make money.
</item 78>

<item 79>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
One stated goal, according to the lawsuit, was specifically to “grow [Monthly Active People], [Daily Active People] and time spent among U13 kids.”

It’s important to note here that while Meta does not permit accounts to be run by people under 13, there are plenty of ways it can lawfully and safely engage
with that demographic. Some kids just want to watch videos from SpongeBob Official, and that’s fine. However, Meta must verify parental consent and the ways it
can collect and use their data is limited.

But the redactions suggest these under-13 users are not of the lawfully and safely engaged type. Reports of underage accounts are reported to be automatically
ignored, and Meta “continues collecting the child’s personal information if there are no photos associated with the account.” Of 402,000 reports of accounts
owned by users under 13 in 2021, fewer than 164,000 were disabled.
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
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
While the playing habits of a Twitch streamer don’t represent the average player by any means, content creators certainly shape public opinion about games.

“Negative sentiment is very profitable,” says the AAA game developer, who noted that social media platforms are built to highlight popular — and sometimes
caustic — content. This dynamic sets up an inherent tension between game developers and hardcore players like Twitch streamers, who are not the main audience of
most games but are often some of the most visible players.

“I don’t at all think that streamers are embodying some typical player behaviors, like ‘Brandon,’” the developer continues, posing a name for an imaginary
everyday consumer. “There’s definitely a model of consumers nowadays who probably parrot those sentiments. They did not arrive at those conclusions themselves.”

“There is inherently [a] vicious and negative cycle for everyone involved, for how live service interacts with Twitch as a medium”

The misinformation will vary, but Twitch both shapes that discourse while also becoming the very metric that people use to make sense of a game’s situation.
</item 81>

<item 82>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Rose brings Sharon to the town in a last-ditch attempt to find answers, but things go horribly wrong when the fog-shrouded town seems to transport them (along
with police officer Cybil Bennett) to a new monstrous dimension. Meanwhile, after the mother and daughter have been gone for a few hours, Rose’s husband,
Christopher, sets off to Silent Hill to find his family.

Inside the town is where Silent Hill takes the most inspiration from the video game series it’s based on. Some of Silent Hill’s most recognizable enemies and
monsters show up, chasing Cybil, Sharon, and Rose through the town and eventually into the iconic Pyramid Head. These segments are impressively scary, and
steeped in the dreadful atmosphere that made the games famous.

But even beyond the terrifying town itself, the best part of Silent Hill comes when Christopher arrives. Rather than managing to find his family, all he finds
is an abandoned mining town.
</item 82>

<item 83>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
Many more compliment Link’s appearance in strictly feminine terms. As both the Gerudo chieftain Riju and armor shopkeep Greta address Link as if he’s in
disguise, we can infer that many perhaps see Link as a non-conforming person moving through the city.

The presence of a black-market armor shop further denies any gender essentialist notions like the ones that suggest Vilia is a man dressed as a woman. In Breath
of the Wild, the shop’s covert dealings of Gerudo armor for men suggests that there must be men in the all-female race, leaving one to assume trans men may be
born of the Gerudo and, while not sanctioned in the city, are integrated into their material culture. But Tears of the Kingdom does away with almost all of the
queer subtext brimming just beneath Breath of the Wild’s surface.

Vilia is one of a handful of named characters missing from Tears of the Kingdom, and there is no mention of her memory.
</item 83>

<item 84>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
If you have a sober eye and look around at the entertainment landscape at other places that are able to celebrate improv and celebrate spontaneous comedy,
whether on Game Changer or Make Some Noise and things that push the envelope and play with the form — or even, one of my favorite things to do with Dimension 20
is taking improv comedians, who their entire creative life has been around following game, comedic beats, very in that UCB sketch structure, and let them open
their narrative wings and really dip into storytelling in a way they often don’t get an opportunity to do on stage. So on the one hand, yes, very much impostor
syndrome, and Oh, something that nice can’t be true. And then on the other hand, I do recognize the rare air we are breathing with having a space like this, so
that’s really wonderful.

I wasn’t completely certain that you’d slipped some stealth reveals into the announcement video, but I figured it was pretty likely. Which of them are you most
looking forward to?
</item 84>

<item 85>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
Clay Christensen has this concept of jobs to be done. Who are they firing? What jobs are they firing in order to be on Roblox?

I asked this from the point of view of a parent of three kids, the middle of whom — for all intents and purposes, it’s crack when it comes to Roblox. It’s
highly, highly regulated by her parents.

AH: Yeah, how dystopian is this going to be?

DB: Yeah. We’re actually very optimistic. And I think we’re optimistic because, in the specter of social media, there’s a wide range of things that people do on
social media. Some consume a lot of short video content and trigger dopamine. Some are “compare my life with your life and accelerate FOMO.” Some are hopefully
similar to the feeling of, “Well, my kid’s on the phone with their friends. They’re connecting, inventing, hanging out.”
</item 85>

<item 86>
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
</item 86>

<item 87>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
I think you made a prediction at RDC a couple of weeks ago about dating. You think people are going to be dating in Roblox.

It was really fun when we made this prediction because we were very careful on that slide. And then you saw the 17-plus people ID validated in 17-plus
experiences.

So parents don’t have a heart attack.

Yeah, yeah, yeah, given our history of safety and civility and the focus on that. But ultimately, what’s really interesting about the dating market, there’s
probably a third of the population that won’t go on Bumble or Tinder or Hinge or whatever just because of awkwardness. In an immersive 3D avatar-type
communication where you can be Shrek and I can be whoever I want to be, there’s actually a certain way to... I’ll be Donald Duck.

Okay. [Laughs]

There’s actually a little bit of a breakdown of the friction, of the fear of a video call, so I actually do believe that’ll happen.
</item 87>

<item 88>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
Nostalgia sells in 2023

Epic’s decision to turn back the clock might seem small to anyone who hasn’t dropped in off the Battle Bus, but it’s an interesting reflection of the state of
gaming right now. Games — and gamers’ tastes — are increasingly following the wider entertainment trend of digging up familiar stories and repackaging them.

Game developers seemed to believe for a time that cutting-edge graphics and hyper-realism were what consumers really wanted, but gamers’ appetites have trended
toward retro visuals, nostalgia and familiar game worlds more and more. That lower bar for visual fidelity also opens the doors for inventive indie games that
don’t rely on big budgets to shine, but the world’s biggest game developers are riding the wave too.

This year’s hit new Zelda game Tears of the Kingdom literally built a new game on top of the old one and remains a strong contender for Game of the Year.
Competition is stiff though, more so now that Nintendo just casually dropped Super Mario Bros.
</item 88>

<item 89>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
The armor she gifted Link, which was once previously for sale in Gerudo Town’s market, is also conspicuously absent, just one of a few pieces of clothing to not
return to the game. Instead, the game’s main quest takes players into a derelict Gerudo Town. Link must again infiltrate their sanctum (now an underground
bunker), but this time he is welcomed as a man amongst the sheltering women. Moving through the now underground settlement, Link is greeted with suspicion and
novelty to the sheltered children who have not seen men before, and he’s treated as a presumed threat for his proximity. Gerudo Town previously rejected
essentialist logics like the idea men are inherently dangerous to women — which undergirds real-world transphobia — but here it simply invokes such beliefs in
much less humorous tones than it did even in Vilia’s quest.

And outside of town, a Hylian man mentions to Link that he’s looking for a black market armor shop that sells voe (Gerudo for “man”) armor.
</item 89>

<item 90>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I also do not know how Recreate made me completely OK with picking up these cute animals and flinging them into black holes, poison clouds, or freezing tundras.
The second the match starts in Party Animals, all those cute fluffy corgis, rabbits, kitties, and ducks become my enemies. I will beat them with a bat until
they can’t wake up anymore, and I won’t think twice about it. Party Animals may have made me a monster? I don’t know.

The Gang Beasts-esque wiggly physics mixed with the cute characters makes for a perfect party game of fluffy fighting. —Julia Lee

Related September games you might have missed

45.
</item 90>

<item 91>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
We don’t dig into the considerable lore behind FNAF here — there are endless YouTube videos for that. We’re mostly talking about who this film is for and what
to expect.

Does Five Nights at Freddy’s have a post-credits scene?

Yes. More specifically, it has a brief mid-credits scene that rolls less than a minute after the initial cut to black. It isn’t integral to the movie’s lore,
and doesn’t feel like a sequel tease, though it certainly could be elaborated on in a sequel. It’s more of a comic scene involving YouTuber and horror-game
aficionado Cory DeVante “CoryxKenshin” Williams, though he doesn’t seem to be playing himself. But as far as a true post-credits scene that actually plays at
the tail end of the credit roll, Five Nights at Freddy’s doesn’t have one — just a brief, not especially exciting audio-only Easter egg.

Can you enjoy Five Nights at Freddy’s if you haven’t played the games?
</item 91>

<item 92>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
The massive online shop for skins and other character customizations betrays Epic’s loftier aspirations of building an interconnected virtual online world — a
kind of metaverse, if you will.

In Fortnite, the map is everything. A bad map can ruin a chapter and players often wax nostalgic about in-game locales — usually alliterative hotspots with
names like Tilted Towers or Loot Lake. Without a clear glimpse into what Fortnite’s player base looks like these days, it’s tough to know why Epic would decide
to go retro and bring the game back to an older save state.

In 2023, Fortnite is far from dead. The game is still very popular, even if it’s not clear exactly how popular. But if Fortnite was once lightning in a bottle,
between other free-to-play rivals like Apex Legends, Call of Duty: Warzone and others, that bottle is a lot more crowded these days.
</item 92>

<item 93>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
You know, I guess there’s adult literature that’s as haunting as Watership Down, but something about the juxtaposition of the cute little bunnies, and a story
about death, displacement, horror... Lovecraft wishes that he could have the eldritch horror of rabbits trying to describe a road and the cars that drive on it.

Sam Reich: We want to take our audience and expose them to deep trauma. [laughs] And the way that you do that is by luring them into a sense of comfort and
security.

Mulligan: The mental mathematics of the season are also a fun thing. The fact that we go like, Hey, it’s tough being a little furry critter, the woods are
dangerous. You know, we see nature documentaries where little stoats and bunnies are getting absolutely eviscerated by falcons and stuff, and you watch it and
you’re like, Tough break, buddy, and you move on with your day. But we’ve given them names and voices.
</item 93>

<item 94>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
(If you can get past the Frankenstein-ification of the boroughs, that is. RIP Chelsea.)

There are hints of greater thematic aspirations within Spider-Man 2. Questions about mass incarceration, recidivism, and reintegration into society for formerly
incarcerated people; worries about the surveillance state and what we give up when we engage with modern technology. These things appear, however fleetingly, in
Spider-Man 2, but there isn’t enough time to elaborate on any single one in the unrelenting march of set-piece after glorious set-piece.

But I’m glad they’re there, anyway. Because if we’re going to retell a story, we ought to retell it anew. Canons were made to be broken, and Spider-Man 2 swings
in that direction. With a sequel teed up by the game’s final act, I’m eager to see where Insomniac goes with that momentum. Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct.
</item 94>

<item 95>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Typical enough for an adaptation, some of the more complicated lore has been stripped out, though it could probably be reintroduced in any sequel. This does
make the movie more accessible for franchise newcomers, whether Blum wanted that or not.

Also, fans might expect more screen time than they actually get for the core animatronics team of Freddy, Bonnie, Chica, Foxy, and Carl the Cupcake.

Is Five Nights at Freddy’s safe for kids?

For an ostensible horror franchise — one based on nostalgia for and subversion of animatronic characters that date to the 1980s — the Five Nights at Freddy’s
games have a surprising amount of young fans. Its kid appeal is an echo of a time when playgrounds were alight with elementary school kids describing the antics
of Freddy and/or Jason, whether witnessed firsthand or pieced together from rumors.
</item 95>

<item 96>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
In its heyday, Fortnite was about as ubiquitous and popular as a game can be. Streaming gameplay routinely drew hundreds of thousands of viewers on Twitch,
where a cottage industry of pro Fortnite players emerged, all laser-focused on Epic’s polished battle royale. Epic keeps its metrics under wraps, but back in
2020 the game had more registered players than the population of the United States.

Epic’s hit game has both imported and exported popular culture since its launch in 2017. Like other live service online games, Fortnite releases new content
every three-ish months, refreshing the destinations scattered across its cartoony island locale, changing the rules of physics and generally adding additional
mayhem, often in the form of weapons.

Those seasons are punctuated by flashy concerts and pop culture tie-ins, like a psychedelic Ariana Grande show, an in-game lightsaber fight with Darth Vader or
the appearance of Dragon Ball Z’s Goku as an in-game skin.
</item 96>

<item 97>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
A newly unredacted version of the multi-state lawsuit against Meta alleges a troubling pattern of deception and minimization in how the company handles kids
under 13 on its platforms. Internal documents appear to show that the company’s approach to this ostensibly forbidden demographic is far more laissez-faire than
it has publicly claimed.

The lawsuit, filed last month, alleges a wide spread of damaging practices at the company relating to the health and well-being of younger people using it. From
body image to bullying, privacy invasion to engagement maximization, all the purported evils of social media are laid at Meta’s door — perhaps rightly, but it
also gives the appearance of a lack of focus.

In one respect at least, however, the documentation obtained by the attorneys general of 42 states is quite specific, “and it is damning,” as AG Rob Bonta of
California put it. That is in paragraphs 642 through 835, which mostly document violations of the Children’s Online Privacy Protection Act, or COPPA.
</item 97>

<item 98>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
Mario has been stomping Goombas, smashing blocks and running from left to right for damn near 40 years. How is Nintendo supposed to keep its classic side
scroller feeling fresh after all this time? First, you shift the location to a brand new kingdom. Next, you introduce a bunch of new enemies and power-ups. But
what really pushes things over the top is the introduction of a new mechanic that turns everything you think you know about Mario games on its head. What you
get is Super Mario Bros. Wonder, a game that dazzles and delights while living up to its name in a variety of ways.

Warning: This review includes some light spoilers, including the number of worlds and descriptions of some hidden levels.

The game starts simply enough with Mario and crew (Luigi, Peach, Toad, Yoshi, Nabbit and, for the first time, Daisy) visiting Prince Florian of the Flower
Kingdom.
</item 98>

<item 99>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
“Those slavering jaws; the lolling tongue; the rime of saliva on the grizzled chops.”

This is Angela Carter, not on Venom, but on the wolf from “Little Red Riding Hood” in The Bloody Chamber, her collection of reimagined folk and fairy tales.
It’s actually from “The Company of Wolves,” which is one of three retellings of “Little Red Riding Hood” in the collection, each with its own spin on the
familiar tale.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences. When we award the
Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth fitting into your
schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .
</item 99>

<item 100>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Unlike A Nightmare on Elm Street or Friday the 13th, however, Freddy’s is rated PG-13, rather than R.

So is it really as kid-friendly as other PG-13 IP movies, like Aquaman or Captain Marvel? That will depend a lot on the kid in question, of course, but the
movie is far from an unrelenting thrill ride. It isn’t as intense as fellow PG-13 horror movies The Ring or Drag Me to Hell. The most ghoulish aspects of the
Freddy’s backstory are kept off screen or entirely unmentioned, and none of its set-pieces seem like pure nightmare fuel. Several of the titular five nights
pass without much incident at all.

That said, there are plentiful cheap music-sting jump scares and a few gruesome bits of junior-level gore. Violence-wise, this is a harder PG-13 than your
average superhero movie, which will probably only entice its younger YouTube-versed fans even more.
</item 100>
=== END ITEM id=d9fb89a1ab163047 ===
