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

=== ITEM id=33e75413d221f3dd ===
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
</item 1>

<item 2>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
While his developers imagine Link as a blank slate for players of all identities, Sarah Stang contends that Link’s gender expression has never been incorporated
into that vision. “Though featuring an androgynous protagonist can be viewed as progressive in a Western context,” she argues, “Link’s design fits in with
Japanese cultural preferences and was therefore not an overly risky choice for Nintendo.”

Breath of the Wild’s gender trouble continued closer to release, as a series of leaked screenshots revealed Link’s encounter with the character Vilia outside of
Gerudo Town, the all-female city in Hyrule’s desert. The screenshots suggested a transphobic punchline about crossdressing, and the game would deliver on the
joke (the quest being a necessary step to completing the game’s true ending). But when the game was released weeks later, players went on to find queer
expression and even joy in the wilds of Hyrule. A crossdressing Link was genuinely embraced among artists, cosplayers, and authors of fan fiction, and queer
expressions were captured in poetry, art and prose.
</item 2>

<item 3>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
It’s difficult to extrapolate from the 2015 and 2020 numbers to today’s (which, as we have seen from the evidence presented here, will almost certainly not be
the whole story), but Bonta noted that the large figures are presented for impact, not as legal justification.

“The basic premise remains that their social media platforms are used by millions of children under 13. Whether it’s 30 percent, or 20 or 10 percent… any child,
it’s illegal,” he said. “If they were doing it at any time, it violated the law at that time. And we are not confident that they have changed their ways.”

An internal presentation called “2017 Teens Strategic Focus” appears to specifically target kids under 13, noting that children use tablets as early as 3 or 4,
and “Social identity is an Unmet need Ages 5-11.”
</item 3>

<item 4>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
If you have a sober eye and look around at the entertainment landscape at other places that are able to celebrate improv and celebrate spontaneous comedy,
whether on Game Changer or Make Some Noise and things that push the envelope and play with the form — or even, one of my favorite things to do with Dimension 20
is taking improv comedians, who their entire creative life has been around following game, comedic beats, very in that UCB sketch structure, and let them open
their narrative wings and really dip into storytelling in a way they often don’t get an opportunity to do on stage. So on the one hand, yes, very much impostor
syndrome, and Oh, something that nice can’t be true. And then on the other hand, I do recognize the rare air we are breathing with having a space like this, so
that’s really wonderful.

I wasn’t completely certain that you’d slipped some stealth reveals into the announcement video, but I figured it was pretty likely. Which of them are you most
looking forward to?
</item 4>

<item 5>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
Tears of the Kingdom presents a Hyrule where the Triforce rests not in the trinity of the spiritual aspects of Power, Courage, and Wisdom, but instead in the
gender binary.
</item 5>

<item 6>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 6>

<item 7>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
Burrow’s End is a really fun season of Dimension 20. And I say fun because Aabria’s taking us to this wonderful Secret of NIMH, Watership Down — there’s a
certain subgenre. And we find in Dimension 20 that we have our most success when we get specific. It’s not just fantasy, it’s Game of Thrones meets Candyland.
It’s not just a mystery, it’s noir, or it’s Agatha Christie — which is actually two of the Side Quest seasons we’ve done, one of which Sam was a player in. It’s
about getting specific with the comparisons that you’re reaching out to and where you’re drawing inspiration from.

“Cute little critters” is a quite broad, fantastical storytelling genre — within that there’s a subgenre of perhaps the darkest and most grim stories ever told.
</item 7>

<item 8>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
wasn’t consigned to the newcomers, though. Larian Studios, fresh off two years of early-access development and riding the reputation it had garnered from
Divinity: Original Sin 2, saw fit to release a role-playing game in which you can kill off nearly every main character the moment you meet them. Remedy
Entertainment — let’s be honest, this group has always been strange — made a sequel that’s equal parts horrifying, hilarious, fun, and fabulous. And Nintendo?
Well, Nintendo had another banner year. That’s no surprise. The real surprise? It finally let go, and let players toy with the digital molecules of its most
revered series. More on this below.

As the year comes to a close, it’s intoxicating to see developers of all sizes, in every genre, with every tier of budget, mining the depths of interactive
design, branching this way and that as they follow their respective veins of gold. They’re nowhere near the bottom of that particular expanse, of course — and
that’s a heartening thought.
</item 8>

<item 9>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
If you want curated lists of our favorite media, check out What to Play and What to Watch .

Retellings are compelling because they allow writers to toy with readers’ preconceived notions of how the story “should go,” both in terms of genre conventions
and in terms of plot. We know Little Red Riding Hood will go to her grandmother’s house, where she will find that her grandmother has been eaten by a wolf, just
as we know Spider-Man will be bitten by a radioactive spider. The fun, both for the author and the reader, comes in deviating from those norms — in finding new
ways to tell old tales.

With Marvel’s Spider-Man 2, Insomniac Games attempts something similar.

Mainstream Spider-Man stories are increasingly Spider-Men stories, and Spider-Man 2, the third Spidey game from Insomniac, is no different.
</item 9>

<item 10>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
The change transforms queer materials into something more like cultural tchotchkes, further denying the queer subtext of trans masculinity and furthering the
sense of Orientalism pervading the Gerudo.

Tears of the Kingdom does introduce new armor sets that can play with expression, but none are explicitly feminine. Most are Zonai in origin, a fictional
ancient culture that borrows heavily from pan-Mesoamerican and Egyptian imagery. As such, it’s hard to read their skirts and body paint as feminine when these
were features of masculine presentation to their cultures. I guess there is the one-off Cece’s Hat, designed by a Hylian in Hateno, but it lacks a matching set
of top and bottoms. So, there’s nothing really replacing the gender nonconformity that the vai armor introduced in Breath of the Wild. But this would perhaps be
less notable if Link’s gender presentation wasn’t so ridiculed across Hyrule.

What pervades the land in place of calamity is not the evil of Ganon, but of gender deviance.
</item 10>

<item 11>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Unlike A Nightmare on Elm Street or Friday the 13th, however, Freddy’s is rated PG-13, rather than R.

So is it really as kid-friendly as other PG-13 IP movies, like Aquaman or Captain Marvel? That will depend a lot on the kid in question, of course, but the
movie is far from an unrelenting thrill ride. It isn’t as intense as fellow PG-13 horror movies The Ring or Drag Me to Hell. The most ghoulish aspects of the
Freddy’s backstory are kept off screen or entirely unmentioned, and none of its set-pieces seem like pure nightmare fuel. Several of the titular five nights
pass without much incident at all.

That said, there are plentiful cheap music-sting jump scares and a few gruesome bits of junior-level gore. Violence-wise, this is a harder PG-13 than your
average superhero movie, which will probably only entice its younger YouTube-versed fans even more.
</item 11>

<item 12>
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
</item 12>

<item 13>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
And a total Five Nights novice might even prefer the sillier, shorter Cage version.
</item 13>

<item 14>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
The possessed-animatronics horror video game Five Nights at Freddy’s is less than a decade old, but a movie version has been in the works almost since the game
launched, which seems especially protracted for a development process. Warner Bros. bought the movie rights in 2015, and the project moved over to Blumhouse a
couple of years later. Game creator Scott Cawthon wrote and rewrote the script, while kid-horror filmmakers like Gil Kenan (Monster House) and Chris Columbus
(Gremlins, the first Harry Potter and Percy Jackson movies) signed on and jumped off the project.

Finally, under director Emma Tammi, the film is hitting theaters simultaneously with a Peacock streaming debut. The franchise’s most hardcore fans probably
consider themselves beyond ready to watch the Freddy’s film. But what about everyone else? If you’re not sure, have a look at this handy (and extremely
spoiler-light) Q&A.
</item 14>

<item 15>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Rose brings Sharon to the town in a last-ditch attempt to find answers, but things go horribly wrong when the fog-shrouded town seems to transport them (along
with police officer Cybil Bennett) to a new monstrous dimension. Meanwhile, after the mother and daughter have been gone for a few hours, Rose’s husband,
Christopher, sets off to Silent Hill to find his family.

Inside the town is where Silent Hill takes the most inspiration from the video game series it’s based on. Some of Silent Hill’s most recognizable enemies and
monsters show up, chasing Cybil, Sharon, and Rose through the town and eventually into the iconic Pyramid Head. These segments are impressively scary, and
steeped in the dreadful atmosphere that made the games famous.

But even beyond the terrifying town itself, the best part of Silent Hill comes when Christopher arrives. Rather than managing to find his family, all he finds
is an abandoned mining town.
</item 15>

<item 16>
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
</item 16>

<item 17>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Again, every kid is different, but generally speaking, that 12 or 13 age cutoff is probably about right.

Wasn’t there already a horror movie about evil animatronics?

Yes! Five Nights at Freddy’s took so long to get the movie treatment that it was actually lapped by a spirited knockoff. Willy’s Wonderland doesn’t have nearly
so much lore as the FNAF games, but its premise is basically One Night at Cage’s, with Nicolas Cage playing a man hired to serve as an overnight janitor at a
haunted Chuck E. Cheese-type location. As expected, the interesting element of the movie is Cage’s performance — especially because it’s entirely dialogue-free,
muting one of Cage’s most distinctive features as an actor.

The novelty isn’t quite enough for Willy’s Wonderland to reach the upper echelon of Cage’s last decade, but hardcore fans of either the actor or the concept
might enjoy the strange combination of a unique movie-star brand with an off-brand version of the famous game series.
</item 17>

<item 18>
VTubers have reached their inevitable conclusion (Polygon, 2023-10-19T16:01:50+00:00)
Brands, too: Remember the Tony the Tiger VTuber in August of 2022?

Many creators that jumped on the trend have since stopped using their avatars, but at the start of the COVID-19 pandemic, there was a large increase in VTubers
on Twitch and other streaming platforms, like YouTube, as models and equipment became more accessible to the general public. Twitch has since gone on to
highlight a wide variety of VTubers through its VTuber Takeover promotion, which most recently ran in August. Twitch also reported that VTubing-related content
on the platform shot up by some 350% between January and August 2022. Despite this, some have argued that the VTubing bubble has all but burst.

Polygon is celebrating TwitchCon 2023 with a package of stories covering streaming trends and news from the show. Check it out!

“I do feel that VTubing has become less novel as the market has become more saturated,” says a streamer with agency Nijisanji who is not approved to speak
publicly.
</item 18>

<item 19>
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
</item 19>

<item 20>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
All of which is why I find Tears of The Kingdom so damning — it denies such space for imagination. Its narrative is ultimately not just a perpetuation of
Hyrule’s status quo, but it introduces new constraints that deny queer subtext and even expression where once there was room before. And we can tease out these
changes by going back to the fulcrum of gender discourse in Breath of the Wild: Gerudo Town.

Gerudo Town is a gendered and raced space unlike the other settlements on the periphery of Hyrule. Alongside the bird people, fish people, and rock people, the
Gerudo are a vaguely Arabic or North African-coded, all female, matriarchal society. Their culture is a site of friction and humor in both games. The Gerudo are
at once obsessed with and scornful of men, found on pilgrimages to find their one true love, a monogamous myth perpetuated by their own teachings, or else
behind the walls of their single-gender desert city.
</item 20>

<item 21>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Within all that were families, often two or three generations, sharing in a mutual love of Pokémon.

The results speak for themselves. In recent years The Pokémon Company has recorded record profits and revenue, while the games, anime, and TCG are more popular
than ever, with both new mainline Switch entries selling over 20 million copies. The phenomenon of growing out of Pokémon is no longer a concern. Even if young
kids stop playing the video games as they grow, that doesn’t mean they won’t still engage with this world via other means. Nor does it mean they won’t introduce
their own children to the series in the future.

PokéTsume is a series that’s only possible because of a reinvention of what Pokémon can be. While, in reality, it’s a mostly light, inoffensive promotional tool
to sell games (it’s no coincidence the second episode has a scene of a young kid playing the latest entries in the series on his Nintendo Switch), it represents
everything the franchise has aimed to be in recent years.
</item 21>

<item 22>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
gang. Scooby, Shaggy, Fred, Velma, and Daphne set off in the Mystery Machine to the remote woods of Casper County. The movie is filmed in the same documentary
style that The Blair Witch Project made iconic, and mostly inserts the gang into live-action locations like real woods or a real town where they interview
locals.

The project was originally created as a bumper to bookend segments of a 1999 Scooby-Doo marathon (just a few months after the movie it was based on was
released), but after Cartoon Network saw what the creators put together, it wisely decided to re-air the short segments end-to-end as a movie.

The Scooby-Doo Project not only stands alongside the original Blair Witch as an impressive and loving parody, but also as a similarly unnerving found-footage
horror movie.
</item 22>

<item 23>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
This has to be in all ages. So we started with the notion that this is going to be a platform for six-year-olds and 60-year-olds. The most recent earnings
report, we shared that 17 through 24 is the fastest-growing segment on the platform, growing I think north of 33 percent year on year. So we’ve actually stopped
using the term “aging up” right now. We have a very substantial over-17 user base. The thing you were experiencing is we have started allowing our creators,
when you’re validated with your photo ID and we know for sure you’re 17, to start easing into some of those more mature experiences that you might consider kind
of grown-up experience.

I’ve seen some trailers, like there was one you guys showed at RDC a couple of weeks ago that looked like Grand Theft Auto in Roblox. I mean, the graphics were
very impressive.
</item 23>

<item 24>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
So an age-old hero in a green tunic has to step in. We all know the beats — how could you possibly make that into anything new?

Tears of the Kingdom definitely didn’t seem like it was poised to make that happen: a sequel to one of the most popular Zelda games ever made, originally
conceived as DLC, and built on the same map. Yet, it is something else entirely. It’s not just that Breath of the Wild was a rough draft for Tears of the
Kingdom — it’s that the entire Zelda series was a collection of stepping stones that led in winding, influential pathways to this wacky, wonderful, and
thoroughly new world of Hyrule.

I mean, Ultrahand alone. Just absolutely slathering pieces of wood in what amounts to magical Gorilla Glue and watching in wonder as the game’s physics engine
roars to life in response.
</item 24>

<item 25>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
In this way, Meta goes through great lengths to avoid meaningfully complying with COPPA, looking for loopholes to excuse its knowledge of users under the age of
13 and maintain their presence on the Platform.

The other complaints in the lengthy lawsuit have softer edges, such as the argument that use of the platforms contributes to poor body image and that Meta has
failed to take appropriate measures. That’s arguably not as actionable. But the COPPA stuff is far more cut and dry.

“We have evidence that parents are sending notes to them about their kids being on their platform, and they’re not getting any action. I mean, what more should
you need? It shouldn’t even have to get to that point,” Bonta said.

“These social media platforms can do anything they want,” he continued. “They can be operated by a different algorithm, they can have plastic surgery filters or
not have them, they can give you alerts in the middle of the night or during school, or not.
</item 25>

<item 26>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Alex Hirsch’s paranormal comedy show about 12-year-old twins Dipper and Mabel, who solve supernatural mysteries in their great-uncle’s home in rural Oregon, is
the perfect entry point for young horror-loving audiences. It’s a pastiche of The X-Files, Twin Peaks, and Adventure Time all rolled into one, with the
freewheeling, funloving spirit of a summer vacation. There’s tons of fantastic episodes to choose from, but if you’re looking for an especially spooky one to
get in the Halloween spirit, you can’t go wrong with “Northwest Mansion Mystery.”

A ghost has taken up residence in the mansion estate of the wealthiest family in Gravity Falls on the eve of their annual party, and Dipper has been enlisted to
exorcize it. Upon arriving at the mansion, Dipper and popular girl Pacifica Northwest uncover a dark family secret that’s been buried for generations, one that
threatens to not only tarnish the family’s reputation, but engulf the entire town.
</item 26>

<item 27>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
You know, I guess there’s adult literature that’s as haunting as Watership Down, but something about the juxtaposition of the cute little bunnies, and a story
about death, displacement, horror... Lovecraft wishes that he could have the eldritch horror of rabbits trying to describe a road and the cars that drive on it.

Sam Reich: We want to take our audience and expose them to deep trauma. [laughs] And the way that you do that is by luring them into a sense of comfort and
security.

Mulligan: The mental mathematics of the season are also a fun thing. The fact that we go like, Hey, it’s tough being a little furry critter, the woods are
dangerous. You know, we see nature documentaries where little stoats and bunnies are getting absolutely eviscerated by falcons and stuff, and you watch it and
you’re like, Tough break, buddy, and you move on with your day. But we’ve given them names and voices.
</item 27>

<item 28>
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
</item 28>

<item 29>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
Many more compliment Link’s appearance in strictly feminine terms. As both the Gerudo chieftain Riju and armor shopkeep Greta address Link as if he’s in
disguise, we can infer that many perhaps see Link as a non-conforming person moving through the city.

The presence of a black-market armor shop further denies any gender essentialist notions like the ones that suggest Vilia is a man dressed as a woman. In Breath
of the Wild, the shop’s covert dealings of Gerudo armor for men suggests that there must be men in the all-female race, leaving one to assume trans men may be
born of the Gerudo and, while not sanctioned in the city, are integrated into their material culture. But Tears of the Kingdom does away with almost all of the
queer subtext brimming just beneath Breath of the Wild’s surface.

Vilia is one of a handful of named characters missing from Tears of the Kingdom, and there is no mention of her memory.
</item 29>

<item 30>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Can you enjoy Five Nights at Freddy’s if you haven’t played the games?

At a Blumhouse panel for the recent New York Comic Con, producer Jason Blum explained that he thinks a lot of adaptations — books, comics, and games alike —
falter when creators try to simultaneously please hardcore fans and remain accessible to new audiences. According to Blum, his company finally cracked Five
Nights at Freddy’s by deciding not to make it with new audiences in mind. In other words, they ultimately decided to just please the fans.

It was a clear applause-bait line at a convention filled to the brim with, yes, fans. But that doesn’t mean the movie is hard to follow. It starts from scratch,
mimicking the premise of the first game: A guy named Mike (Josh Hutcherson) is hired as overnight security guard for an abandoned Chuck E. Cheese-style arcade
restaurant, and encounters some animatronics with strange and eerie origins. There’s no comics-style backstory that demands pre-movie study.
</item 30>

<item 31>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
We don’t dig into the considerable lore behind FNAF here — there are endless YouTube videos for that. We’re mostly talking about who this film is for and what
to expect.

Does Five Nights at Freddy’s have a post-credits scene?

Yes. More specifically, it has a brief mid-credits scene that rolls less than a minute after the initial cut to black. It isn’t integral to the movie’s lore,
and doesn’t feel like a sequel tease, though it certainly could be elaborated on in a sequel. It’s more of a comic scene involving YouTuber and horror-game
aficionado Cory DeVante “CoryxKenshin” Williams, though he doesn’t seem to be playing himself. But as far as a true post-credits scene that actually plays at
the tail end of the credit roll, Five Nights at Freddy’s doesn’t have one — just a brief, not especially exciting audio-only Easter egg.

Can you enjoy Five Nights at Freddy’s if you haven’t played the games?
</item 31>

<item 32>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
The armor she gifted Link, which was once previously for sale in Gerudo Town’s market, is also conspicuously absent, just one of a few pieces of clothing to not
return to the game. Instead, the game’s main quest takes players into a derelict Gerudo Town. Link must again infiltrate their sanctum (now an underground
bunker), but this time he is welcomed as a man amongst the sheltering women. Moving through the now underground settlement, Link is greeted with suspicion and
novelty to the sheltered children who have not seen men before, and he’s treated as a presumed threat for his proximity. Gerudo Town previously rejected
essentialist logics like the idea men are inherently dangerous to women — which undergirds real-world transphobia — but here it simply invokes such beliefs in
much less humorous tones than it did even in Vilia’s quest.

And outside of town, a Hylian man mentions to Link that he’s looking for a black market armor shop that sells voe (Gerudo for “man”) armor.
</item 32>

<item 33>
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
</item 33>

<item 34>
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
</item 34>

<item 35>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
In Tears of the Kingdom, characters often make jokes emasculating Link. At one stable, a Lurelin refugee laughs at the notion that “a skinny little guy” might
attempt to rescue his village, while a Gerudo pilgrim jokes with Link that he couldn’t possibly be her destined lover. More than one Gerudo remarks on his short
stature, while others reject the notion he may be the famed hero of time because he’s so short. The Great Fairy Mija, however fond of him, describes Link as “a
slim little lad” in what is framed as a backhanded compliment. These comments envelop Hyrule with gendered expectations, much like gendered beauty standards and
social norms do in our own world.

It turns out queer joy was only accepted in the empty, unstructured wilds of a Hyrule beholden to calamity. But in a world that has been filled by side quests
and the new settlements of a monarchy reborn, there is no need for a hero who wears a skirt like a girl.
</item 35>

<item 36>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
Nostalgia sells in 2023

Epic’s decision to turn back the clock might seem small to anyone who hasn’t dropped in off the Battle Bus, but it’s an interesting reflection of the state of
gaming right now. Games — and gamers’ tastes — are increasingly following the wider entertainment trend of digging up familiar stories and repackaging them.

Game developers seemed to believe for a time that cutting-edge graphics and hyper-realism were what consumers really wanted, but gamers’ appetites have trended
toward retro visuals, nostalgia and familiar game worlds more and more. That lower bar for visual fidelity also opens the doors for inventive indie games that
don’t rely on big budgets to shine, but the world’s biggest game developers are riding the wave too.

This year’s hit new Zelda game Tears of the Kingdom literally built a new game on top of the old one and remains a strong contender for Game of the Year.
Competition is stiff though, more so now that Nintendo just casually dropped Super Mario Bros.
</item 36>

<item 37>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And then I’d just wander, collecting ingredients, talking to Great Fairies, imagining the next adventure.

Tears of the Kingdom feels like someone holding my hands very close as they lean in to whisper, with eyes twinkling, “Can I tell you something?” The ride was
wild; I laughed, I cried. And I can’t wait for the next time, when it’s completely different. —M. Myers
</item 37>

<item 38>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
Many players have celebrated The Legend of Zelda: Breath of the Wild for the space it made to find queer expression in Hyrule. Its story provided just enough
possibility space for players to explore in ways that did not conform to its developers’ intent. But stepping into Hyrule Field again in Tears of the Kingdom, I
felt much more constrained.

Players have been looking for gender in this generation’s iteration of Link since before Breath of the Wild released. Donning his tunic’s now iconic champion
blue, Link’s androgyny in the game’s very first teaser trailer back in 2014 stirred mainstream audiences to scrutinize the player character’s presumed gender.
And as early as that had come into question, so too did the character’s entire identity. The idea of a female Hero of Time simmered. And if the character shown
wasn’t Link, then maybe it was a playable Zelda.
</item 38>

<item 39>
How queerness became calamity in Tears of the Kingdom (Polygon, 2023-10-19T19:00:00+00:00)
And if the character shown wasn’t Link, then maybe it was a playable Zelda.

Nintendo would eventually address the speculation: Zelda producer Eiji Aonuma said that nothing so revolutionary as a woman was in the works, explaining that
changing Link’s gender would “mess with the balance of the Triforce,” while focusing instead on Zelda as a playable female character would leave Link with
nothing to do. “If we have princess Zelda as the main character who fights,” Aonuma asked, “then what is Link going to do?”

These assumptions and their casual misogyny reveal that particular kinds of gender are a priori to the very land and cosmos of Hyrule — that the Triforce both
represents and enshrines the subordination of women to men in the kingdom’s religion, and that courage and power must only be an essential trait of men. Many
fans have been disappointed in Zelda’s continued sidelining, while the developer has been content to give Zelda little to do in her eponymous games.
</item 39>

<item 40>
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
</item 40>

<item 41>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
“Those slavering jaws; the lolling tongue; the rime of saliva on the grizzled chops.”

This is Angela Carter, not on Venom, but on the wolf from “Little Red Riding Hood” in The Bloody Chamber, her collection of reimagined folk and fairy tales.
It’s actually from “The Company of Wolves,” which is one of three retellings of “Little Red Riding Hood” in the collection, each with its own spin on the
familiar tale.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences. When we award the
Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth fitting into your
schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .
</item 41>

<item 42>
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
</item 42>

<item 43>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
There’s also communication where grandma and grandpa are sitting at the kitchen table, and I think AR starts to support that vision of some people are on VR
devices, some people are on AR devices. You can either put grandma and grandpa in the chair, or you can go to the favorite family destination. So I think it’s
very interesting.

We’re going to have time for Q&A in a few minutes, so get your questions ready. We’ll have time for three or four questions.

You and I, a few months ago when we did the interview for Decoder, we talked a lot about AI and this kind of analogy to... I don’t know if people have seen the
last season of Westworld. The main character has this job where she just goes in and talks to a computer and creates virtual worlds as a narrator. And you said
you see that happening on Roblox in the not-too-distant future. You all talked a little bit more about this at RDC a couple of weeks ago.
</item 43>

<item 44>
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
</item 44>

<item 45>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Typical enough for an adaptation, some of the more complicated lore has been stripped out, though it could probably be reintroduced in any sequel. This does
make the movie more accessible for franchise newcomers, whether Blum wanted that or not.

Also, fans might expect more screen time than they actually get for the core animatronics team of Freddy, Bonnie, Chica, Foxy, and Carl the Cupcake.

Is Five Nights at Freddy’s safe for kids?

For an ostensible horror franchise — one based on nostalgia for and subversion of animatronic characters that date to the 1980s — the Five Nights at Freddy’s
games have a surprising amount of young fans. Its kid appeal is an echo of a time when playgrounds were alight with elementary school kids describing the antics
of Freddy and/or Jason, whether witnessed firsthand or pieced together from rumors.
</item 45>

<item 46>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
There’s no comics-style backstory that demands pre-movie study.

Still, complete newcomers checking out the movie to see what the fuss is about may be confused for other reasons. The movie’s backstory is parceled out
awkwardly, in ways that are sometimes confusing. Characters’ decisions don’t always make sense. And there’s as much family melodrama as thrill-ride scares.
There isn’t much you can do about it except assure yourself that any confusion you experience in watching it isn’t just you. The movie is kind of weird, and not
because of some missing fan-only information that unlocks all its inconsistencies. The for-the-fans vibe Blum described applies more to whether the average
person will care about this story, not whether they can understand it.

Will Five Nights at Freddy’s experts enjoy the movie more?

Longtime fans hungering for an exploration or expansion of the game series’ continuing mythology should prepare themselves to see something more simplified.
</item 46>

<item 47>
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
</item 47>

<item 48>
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
</item 48>

<item 49>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
It is also one of the best. A pair of siblings awake in the middle of the night to find their home transformed into an inescapable nightmare of yawning
hallways, dimly lit corridors, and looming walls devoid of any windows or doors. As they search aimlessly for safety and familiarity in this otherworldly
situation, the children find that they are not alone in the house, haunted by an unknowable entity that seems to feed on their fear, as it twists their lives
into ever more frightening shapes. Or maybe not! The film’s narrative is notoriously sparse and open to interpretation, but the effect is nonetheless one of the
most unsettling scenarios seen this year. —TE

29. Are You There God? It’s Me, Margaret

Director: Kelly Fremon Craig

Cast: Abby Ryder Fortson, Rachel McAdams, Benny Safdie

Where to watch: Starz, or for digital rental/purchase

Judy Blume’s coming-of-age novel is one of the most challenged in the country, because of its direct discussion of puberty.
</item 49>

<item 50>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I went into Tears of the Kingdom thinking I wouldn’t build much — I’d just follow the story and get through it; I left feeling like a genius engineer, building
all manner of bizarre contraptions (but mostly long bridges) to sail through skies and trundle over mountaintops.

I still catch my breath remembering that first time diving deep into the darkness of the Depths — the amazement I felt upon discovering a whole other world
underneath the one I knew, filled with skeleton horses and gloom-splattered Bokoblins.

And I remember when I realized where Princess Zelda really was… and then, many hours later, learning where she really was.

I never wanted to stop playing Tears of the Kingdom. I did stop, eventually — the year of 2023 in video games has spoiled us all with hearty meals and sweet
desserts — but I never stopped thinking about it. Every now and then, I picked my Switch back up to seek out another Lightroot, or solve another shrine’s
puzzle, until there were none left.
</item 50>
=== END ITEM id=33e75413d221f3dd ===
