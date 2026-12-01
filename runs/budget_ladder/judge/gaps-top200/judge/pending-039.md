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

=== ITEM id=77b94eb65f1e57da ===
Gold sentences and facts:
Sentence 0: "We all found ourselves at home looking at the people we worked with, the people we went out for drinks with and the people in our extended family on a computer screen," he told Fox News Digital.
  Fact 0.0: A speaker said that they all found themselves at home looking at the people they worked with, the people they went out for drinks with, and the people in their extended family on a computer screen.
  Fact 0.1: The speaker told Fox News Digital this.
Sentence 1: We used to play in person, but since the pandemic I run the game virtually online from my house.
  Fact 1.0: The speaker used to play the game in person.
  Fact 1.1: Since the pandemic, the speaker runs the game virtually online from their house.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
Though he’s glad that access to the technology has broadened, that has come with many complications.

“I don’t like the idea that the internet I’m so nostalgic for was actually an ivory tower,” he said, but on the flip side, he said, we’re all exposed to more
people, in real-time, than we could have ever fathomed. And that can put people at odds with one another and with everyone’s different versions of the truth —
even if their truth is believing in something as far-fetched as the earth being flat, he said, pointing to one example that has a following on Reddit.

Meanwhile, asking platforms like Facebook, Twitter, or Reddit to be in charge of verifying truth and accuracy is a difficult task, he said. Ohanian also called
out TikTok as “an arm for the Chinese government” that’s really good at “feeding us what we want, when we want it” — in other words, not always a fountain of
truth, either.
</item 2>

<item 3>
2023 in social media: the case for the fediverse (The Verge, 2023-12-19T13:00:00+00:00)
Forget the hand-wavy protocol stuff for a second — one of the best things about embracing ActivityPub is that it sticks a crowbar into a single Voltron-ic
product like Facebook or Twitter or Snapchat and pries it apart into its component pieces, each one ripe for innovation and new ideas.

We’re still in the very early days of the fediverse, and it’s going to be messy for a while. It might feel like you’re seeing the same posts too many times, and
like you see some posts that obviously weren’t meant to be seen in the app or feed you’re using. Some particularly thirsty influencers are going to go hard on
cross-posting tools that threaten to clutter up all your feeds everywhere and become totally unavoidable. This is not a problem with the protocols; it’s an
opportunity for better products. There’s plenty of money to be made in the fediverse, and plenty of space for new products to take off.
</item 3>

<item 4>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
The Merovingian’s wife, Persephone, notes that they are very hard to kill — before she kills one of them with silver bullets. While the twin ghosts get
significantly more screen time in Reloaded, the world of the films gets much more interesting when you realize that they are just two members of a whole
assortment of ghoulies, and a superhuman kung fu god isn’t the only cool thing a character can be in these movies.

The Elder Scrolls: Everywhere

The fantasy of the Elder Scrolls games often presents as very straightforward. With the exception of Morrowind, each of the games starts out as a pretty
up-the-middle fantasy setting, with nary a twist of any kind. But a big reason Elder Scrolls games have an enduring fan base is down to the fact that beneath
the surface, there is always weird shit to find. Like vampires! And in keeping with the open-ended role-playing philosophy the series espouses, you can also
become a vampire — it kicks ass.
</item 4>

<item 5>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And if you just enjoy a good yarn and have access to basically any screen and $15, then you’re a perfect mark too. It runs as well on console and PC as it does
on iOS and Android, so don’t fret about where you play, just do so and soon! Before Square Enix stops investing in all these oddities. —Chris Plante

22. Marvel’s Midnight Suns

Developer: Firaxis Games

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

[Ed. note: Marvel’s Midnight Suns was released in 2022, but it just barely missed the cutoff for our best video games of 2022 list, so it’s eligible for our
2023 awards.]

I know what you’re thinking: Another licensed Marvel game? Come on, right? But hear me out. I played Marvel’s Avengers, too, and this isn’t that.
</item 5>

<item 6>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
Nostalgia sells in 2023

Epic’s decision to turn back the clock might seem small to anyone who hasn’t dropped in off the Battle Bus, but it’s an interesting reflection of the state of
gaming right now. Games — and gamers’ tastes — are increasingly following the wider entertainment trend of digging up familiar stories and repackaging them.

Game developers seemed to believe for a time that cutting-edge graphics and hyper-realism were what consumers really wanted, but gamers’ appetites have trended
toward retro visuals, nostalgia and familiar game worlds more and more. That lower bar for visual fidelity also opens the doors for inventive indie games that
don’t rely on big budgets to shine, but the world’s biggest game developers are riding the wave too.

This year’s hit new Zelda game Tears of the Kingdom literally built a new game on top of the old one and remains a strong contender for Game of the Year.
Competition is stiff though, more so now that Nintendo just casually dropped Super Mario Bros.
</item 6>

<item 7>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
I can’t recommend it enough. Grab a copy of the PDF, turn down the lights, and start mapping your own haunted house!

The Luminant Age

I became an immediate fan of Luminant Age after being invited to be a contributor. What caught my eye at the start was the Four Humanities ancestries named
Blood, Clay, Silk, and Horn. This year, many of my Thursday mornings have been a whirlwind of weird as our playtest party encounter teleporting flickrats, heal
via esseweaving, and get hunted down by cultists in stryx bonemasques. The city we’re in, Ourichor, is built on giant oil-rig-like platforms in the open ocean.
There are no sun nor stars, but three moons... that you’re allowed to see.

Also, did I mention the predominant religion featured, the Angelites, memorialize their dead by preserving their eyeballs? You can even wear them as mourning
jewelry.
</item 7>

<item 8>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
While the playing habits of a Twitch streamer don’t represent the average player by any means, content creators certainly shape public opinion about games.

“Negative sentiment is very profitable,” says the AAA game developer, who noted that social media platforms are built to highlight popular — and sometimes
caustic — content. This dynamic sets up an inherent tension between game developers and hardcore players like Twitch streamers, who are not the main audience of
most games but are often some of the most visible players.

“I don’t at all think that streamers are embodying some typical player behaviors, like ‘Brandon,’” the developer continues, posing a name for an imaginary
everyday consumer. “There’s definitely a model of consumers nowadays who probably parrot those sentiments. They did not arrive at those conclusions themselves.”

“There is inherently [a] vicious and negative cycle for everyone involved, for how live service interacts with Twitch as a medium”

The misinformation will vary, but Twitch both shapes that discourse while also becoming the very metric that people use to make sense of a game’s situation.
</item 8>

<item 9>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
It’s gotten so bad that people scrutinize Twitch longevity for single-player games, not just live-service or multiplayer ones.

And so, to keep up with expectations, games as a whole are getting longer — and more expensive. It takes multiple studios to keep yearly live-service franchises
like Call of Duty afloat, as noted in the CMA’s report on Activision Blizzard. That same report says that the development budget of a AAA game can range
anywhere from $80 million to $380 million, and seasonal updates in particular require anywhere from $50 million to $65 million to produce. For publishers,
keeping up with the competition requires nearly as much money as making a big-budget game in the first place. For contrast, a modern Tomb Raider game had a
budget between $75 million and $100 million, not counting marketing costs.

Marketing by itself has eye-popping numbers as well: A 2018 report noted that the marketing budgets alone for some titles can equal 75% to 100% of what was
spent on development, effectively doubling the total production cost.
</item 9>

<item 10>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
On Twitch, debate streams between creators across the political spectrum are wildly popular, and between May 2021 and May 2022, the site’s Politics tag tripled
in viewership. The platform itself is a haven for some figures on the far-right who have since been kicked off of YouTube.

Republican politicians, however, have failed to establish the rapport with young voters that their Democratic counterparts have. While X, the site previously
known as Twitter, has become a conservative incubator, Republican politicians haven’t taken advantage of the platform the way far-right influencers have.

That gap in digital fluency is most apparent in the way politicians approach new platforms. In 2020, Ocasio-Cortez encouraged viewers to vote in the upcoming
presidential election by inviting the most popular streamers to play the pandemic’s most popular game on her newly launched Twitch channel.
</item 10>

<item 11>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
“These newest features are part of an ongoing, multi-year effort to continually evolve and advance safety on Discord.”

At the same time, Discord is introducing a new warning system for people who violate its policies. Outside of incidents involving the most “extreme” violations,
the company is moving away from permanent bans. It’s doing so under the belief that most users will choose to be better online citizens given the chance and
proper guidance.

In practice, the system will notify a person when they’ve violated one or more of Discord’s policies and detail the restrictions on their account. It will also
link out to the company’s Terms of Service, Community Guidelines and appeal mechanism. A new “Account Standing” tab within the settings menu will allow users to
see all their current and past policy violations.

“We think we’ve built the most nuanced and proportionate reporting system,” Badalich told Engadget, adding the company hopes other platforms will look to what
Discord has created for inspiration related to their own enforcement efforts. “We believe people, especially teens, have the capacity to grow.”
</item 11>

<item 12>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
It’s an integration of the morals of the franchise into our daily lives that epitomizes a 15-year transformation of the Pokémon brand.

The 2021 remake of Pokémon Diamond and Pearl. Image: Nintendo

To understand this, we must first cast an eye back to 2006. During the preparation for the launch of Pokémon Diamond and Pearl for the Nintendo DS, developer
Game Freak found the series at a crossroads. Sales had been on a steady decline since the original release, with the Hoenn GBA games at the time holding the
distinction as the worst-selling mainline titles in the series. The reality was that the original generation of players had graduated from playing Pokémon, and
new generations simply weren’t interested. Something had to change.

In response, the company launched the Japan-only Pokémon Garden via the country’s online Yahoo! Kids portal, an interactive experience taking you on a live tour
through the history of Pokémon, featuring mini-games and new information on the yet to be released Diamond and Pearl.
</item 12>

<item 13>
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
</item 13>

<item 14>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
People have to take bigger bets to succeed, and it’s getting harder and harder. I wanted to get your take, as someone who I would argue has defined the iPad
kids generation, in what their relationship with games is going to be in the future as the model continues to change.

“We have nothing near a bull’s-eye on AAA gaming”

DB: Internally, we have nothing near a bull’s-eye on AAA gaming. Internally, there’s always a struggle to have all of our engineers working on midrange Android
phones as a primary, very difficult platform. So I think our focus is on performance, on midrange, low-end devices, rather than the high-end. Over time, you
could imagine even those low-end devices start to support more and more realism, and it becomes easier to deploy on the cloud, have an existing social network,
and those kinds of things. So there may be some natural evolution but definitely nothing deliberate on our part.

Jay Peters: Hi. Jay Peters with The Verge.
</item 14>

<item 15>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
“That’s their selling point. It is a celebration of streamers and their communities. However, in Las Vegas, it felt like people were not spending time with
their favorite streamers or their communities because they were all stuck in an Uber or walking an hour on the Strip, or basically doing anything else but being
at the con.”

For a city designed around tourism, the Las Vegas Strip is a pain to navigate — a fact that CES attendees are well acquainted with. Whatever traffic and
accessibility issues last year’s TwitchCon attendees faced in San Diego’s Gaslamp Quarter paled in comparison to the complaints about the Las Vegas Strip.

Walking in the sprawl of casinos is nearly impossible, especially in Nevada’s oppressive October heat. The Las Vegas Convention Center, where TwitchCon’s
programming and exposition hall were based, is located at the end of the Strip and the majority of nearby dining options are either fast food chains or
extravagant restaurants.
</item 15>

<item 16>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
For users, we don’t want them to be gated from having these custom experiences at their fingertips,” Cherry Park, director of product marketing at Discord, told
Engadget. “In terms of the way we architecture and build it, there are a couple of solutions. Some are easier, some are more difficult, and you're going to see
us experiment with a few of them over the next few quarters.”

Discord promised to share more about its efforts around app portability in the near future. In the meantime, Nitro subscribers will get a chance to test new
features before they become available to the public.

Update, October 20, 2023, 11:20 AM ET: This story has been updated to note that these feature are rolling out in the coming weeks, not this week as the post
originally said. We also removed a mention that Discord would automatically delete potentially sensitive content from strangers. This was originally part of a
briefing we received on the new features, but it was not included in the final release.
</item 16>

<item 17>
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
</item 17>

<item 18>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Things haven’t changed much since 2019 at some major studios: Diablo 4’s developers say they also underwent crunch to ship the game. Naturally, the action
role-playing game had Twitch integration from the jump, and alongside a detailed content roadmap. There’s little incentive for any of this to change, even as
big-budget games buckle under their own weight and studios are closing left and right. Not when publishers know that the longer a player is hooked, the more
likely it is that they’ll spend money.

At this point, live-service games need content creators like Twitch streamers to stay solvent. According to the developer speaking to Polygon, streamers help
old games transform into new and visible moments. Developers need live-service games to stay in the conversation, because the base experience can worsen without
a persistent player base.

It’s “not even from a cost perspective,” the developer says, though obviously more players make profits more viable. “But [if] we don’t have 20,000 players,
then matchmaking times are terrible.
</item 18>

<item 19>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
In the years since, Democratic campaigns have increasingly prioritized social media strategy, establishing politician-influencers who wield content for votes.

A 2022 midterm report by the Alliance for Securing Democracy found that in the Senate races, 47% of Democratic candidates had TikTok accounts, compared to 12%
of Republican candidates. Of the major party House candidates, 30% of Democrats and 10% of Republicans were on TikTok, which as a platform was most prevalent in
gubernatorial races.

Though opposition to TikTok has been bipartisan, the crusade to ban the platform over national security concerns is primarily led by Republicans at the state
level — a position that likely factors into the party’s social media struggles with young voters.

Mehmet Oz, one of the few Republican candidates on TikTok, had the advantage of already having a large social media following when he announced his candidacy
thanks to his popularity as Dr. Oz.
</item 19>

<item 20>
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
</item 20>

<item 21>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
This was a year of upheaval in video games. The industry has shapeshifted over the past 12 months, and it’s not all due to Microsoft’s lengthy acquisition of
Activision, Blizzard and King. While Xbox executives were defending the legality of a $69 billion deal that would create the third-largest video game studio in
the world, smaller companies were firing staff and shutting down entire teams, even amid fervent collective-bargaining efforts. It’s been a wild ride.

In 2023, the main factors molding the video game landscape were consolidation, layoffs and unionization, with each of these phenomena feeding into each other.
This past year, the video game industry shrank, even as it grew financially.

Consolidation

When Microsoft's purchase of Activision-Blizzard-King was finally approved on October 12, 2023 after nearly two years of regulatory hurdles, it became the
world’s third-largest video game studio by revenue.
</item 21>

<item 22>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
White House deputy chief of staff Jen O’Malley Dillon told Axios that the administration is trying to not only reach young people, but “people whose main way of
getting information is digital.”

“If you’re not going to be directly on the platform, having surrogates — whether those be influencers, celebrities, normal people — do the messaging, that’s
likely going to be reaching people at a more personal level anyway,” Henry said.

“Everyone has a vested interest, for the most part, in what the president of the United States has to say, but if it’s your friend, if it’s this person you’ve
followed for five years, you have a vested interest that’s a little bit more personal. Usually that’s more effective.”

The “influencer army” strategy could be legally and ethically murky when influencers are paid to spread political messaging, potentially skirting both federal
campaign ad laws and platform rules. TikTok bans political ads, and in recent elections, cracked down on posting sponsored political content.
</item 22>

<item 23>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Thankfully, in the doldrums of 2020, someone I knew knew someone who knew someone (that’s literally what the connection was) who was interested in running a
game. That kicked off my D&D career, but was this year that everything finally clicked in my brain and it went from a hobby I enjoyed to one that I spend every
free minute of my spare time thinking about.

Part of it is finally having reliable groups. After some initial shuffling of members, in 2023 I’ve been blessed to have not one but two separate D&D groups,
both with enthusiastic members who are committed to at least trying to meet regularly. And yes, part of it is Baldur’s Gate 3, which helped me to understand
some of the more complicated D&D mechanics and just generally made me very excited about combat in a way I never was before.

I’ve still yet to actually have a game in person! My groups are spread out across North America, but I’m hoping to manifest an in-person session soon.
</item 23>

<item 24>
Twitch is the best way to watch sports, when you can actually watch sports on Twitch (Polygon, 2023-10-20T17:30:00+00:00)
He adds that it’s been interesting seeing fans evolve from those that were fans of his gaming streams to ones who are sports fans, or discovering gaming fans
who are also sports fans.

“I have people that have been watching me for years playing World of Warcraft or doing something that isn’t football, but they’re actually huge football fans,”
Esfand says. “A big part of Twitch is that people like watching streamers they can relate to. Because what happens is, it’s not just about the streamer; it’s
also about the streamer’s chat. Now they are getting involved in the community, whether it’s just through chat itself or through Discord.”

Alex Casassovici, founder and CEO of Azarus, a company that works with online creators to enhance the streaming experience, says that livestreaming sports and
sports-related content on platforms like Twitch creates a more intimate experience for streamers and fans alike.
</item 24>

<item 25>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
“I think most of us agree TwitchCon Vegas felt very positive in a way that hasn’t been felt in some time,” Lowco posted on X (formerly Twitter). “But also we
are positive we don’t want TwitchCon to be in Vegas again. Lol.”

It’s the first North American TwitchCon to be held outside of California since Twitch’s inaugural convention in 2015. Las Vegas may be able to physically
accommodate such a large event, but many TwitchCon attendees complain that it lacks the infrastructure to foster the community engagement that Twitch revolves
around. Daytime hangouts outside of the convention center were challenging; spaces that don’t revolve around drinking or gambling are scarce on the Strip, and
if they do exist, they’re too far from the convention center to quickly visit.

“The convention center in Vegas was solid but the city had way too much going on,” Lowco added. “We don’t need the distractions of Vegas, there’s enough for us
to do.
</item 25>

<item 26>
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
</item 26>

<item 27>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
Many games are huge. Others are endless. Some are so exciting that they swallow our news feeds whole. That’s where Polygon’s What to Play comes in: We curate
the best, most innovative, and most intriguing games on every platform, so you can spend less time searching, and more time playing.

There’s a lot to love about the Nintendo Switch, not least of which is the abundance of titles with local multiplayer features, making it a great console for
game night with friends or a casual play session with a roommate. We’ve collected some of our favorite titles that allow for good old-fashioned local play.

It’s also my preferred play style, as the last few years have given me more excuses to stay in and try new games. Local multiplayer makes ass-kicking games much
more approachable, thanks to friends respawning my character. I also love building something together in real time, like a farm in Stardew Valley, or causing
communal chaos like with Untitled Goose Game’s treacherous honking.
</item 27>

<item 28>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
I hope I never have to go back there again. — Steve Saylor (@stevesaylor) October 24, 2023

These complaints about the Las Vegas Strip aren’t new, and are usually accepted in the trade-off for a weekend of partying or networking at a business
conference. Twitch’s usership, however, skews younger — Twitch reports that in 2022, over 70% of its viewers were between 18 and 34 — and they may not have the
disposable income to drop hundreds every day on meals and rides. Attendees who do drink complained that Las Vegas is significantly more expensive than San
Diego.

The city’s emphasis on drinking and gambling is incompatible with much of Twitch’s usership. Las Vegas venues are overwhelmingly 21+, which excludes a
significant portion of TwitchCon’s streamers and viewers. Even if they are of legal drinking age, today’s young adults tend to drink less than previous
generations did.
</item 28>

<item 29>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Bauer, an assistant journalism professor at the University of Alabama who studies conservative media. “An entire new kind of ecosystem of Covid deniers and
skeptics overlapped with right-wing media and were citing and drawing heavily upon The Epoch Times.”

The Epoch Times’ subscription page began hosting glowing testimonials from Steve Bannon, Glenn Beck and the far-right Arizona congressman Paul Gosar. The
organization became a reliable source for misinformation around Covid, its treatments and the vaccines.

The Epoch Times was also an early and aggressive promoter of election misinformation, according to the Election Integrity Partnership, a coalition of
researchers that documented misinformation and the 2020 vote. The group cited the news organization as a “repeat spreader” of false and misleading voter fraud
stories as well as a major promoter of debunked conspiracy theories around Dominion voting machines and the “Stop the Steal” movement, aimed at overturning the
election results. Months after the election, The Epoch Times refused to acknowledge the results.

With the new bedfellows came a new revenue stream.
</item 29>

<item 30>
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
</item 30>

<item 31>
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
</item 31>

<item 32>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
And critically, Microsoft has a habit of making its big blockbuster games available to play on Game Pass, for a monthly fee, on the first day they release.

Image source, EPA-EFE Image caption, Bethesda, which is owned by Microsoft, launched its new game Starfield in 2023 - but only on Xbox and PC

It's up to gamers to decide for themselves whether it's a better deal to buy the game or pay to access it.

But it is worth noting this concerned the UK regulator so much it made sure Activision Blizzard games couldn't be streamed exclusively on Xbox for 15 years.

That might be because Microsoft has form here - when the hotly anticipated Starfield came out in September 2023 to critical acclaim, it was available
exclusively on PC and Xbox, and playable on Game Pass from day one.

If games are still on PlayStation, what's in it for Microsoft?

Even with games still able to appear on PlayStation, it's Microsoft who will be winning out.
</item 32>

<item 33>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Even if Jake Paul was less despised online, endorsements aren’t as valuable as they used to be. A paper published in the International Journal of Communication
this year reported that mobilizing influencers to build support for political causes is more effective than using their endorsements to gain votes. Blatant
endorsements lack personal connection, and create an “authenticity gap.” Authentic creators are trustworthy, and in campaign strategy, that’s more valuable than
the size of their following.

Martin Riedl, a University of Tennessee, Knoxville professor who studies social media and co-authored the paper, said that society tends to reward public
figures for speaking out on social justice issues because there’s more “situational awareness.”

“If you use influencers in your campaign, it’s important that they can authentically believe in what you promote,” Riedl said. “And if that’s not the case, that
makes it really difficult for people to take your campaign seriously.”

Authenticity reigns

Facebook ads, celebrity endorsements and campaign trail rallies aren’t enough to engage voters online.
</item 33>

<item 34>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Months later, after returning “kicking and screaming” to the “quote-unquote real world,” Kalmus was planning a return trip to the Possibility Alliance over the
winter holidays.

He was still mulling why the Possibility Alliance’s “low energy” lifestyle had felt so meaningful and what was missing from modern life.

Ethan Hughes his goats out to

“Everything is too fast,” Kalmus said. “It’s obvious to a lot of people, but it’s a new revelation to me. There’s nothing more important in life than
relationships.”

This article was originally published on NBCNews.com
</item 34>

<item 35>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
The best deals of the year were once known to occur during Black Friday and Cyber Monday, which in 2023 take place on Friday, Nov. 24, and Monday, Nov. 27,
respectively. Not anymore!

In 2023, the best Black Friday deals kicked off on Nov. 17 at Amazon, Best Buy, Walmart, and other retailers. Instead of hosting all of the doorbuster deals on
one day right after Thanksgiving, retailers see the value in maximizing the amount of time you have to shop for products before Black Friday. And I’ve gotta
say, it’s quite nice to not feel rushed while shopping.

In addition to presenting you with the best board game deals and price drops on gaming monitors, plus deals on SSDs and microSD cards, there are some bits of
info and wisdom I’ve organized into sections below that might help you feel more informed as you begin to shop for the holidays.
</item 35>

<item 36>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Almost every champion has felt viable throughout the year — no small feat for a game with over 140 playable characters — and it’s led to great fun and variety
on the solo queue ladder and in professional play, where an exciting Worlds just wrapped up.

But there’s another reason League had an outstanding 2023: Arena, a new game mode introduced during the game’s summer event. Arena is a 2v2v2v2 battle mode with
fast-paced chaos, using League’s roster of champions in a more approachable and containable setting (and with less rage-inducing teammates). The mode was
removed after the conclusion of the summer event, but is reportedly returning soon. It can’t possibly come soon enough; I know how I’ll be spending a good chunk
of my winter. —Pete Volk

Related Arcane is officially League of Legends canon now

41.
</item 36>

<item 37>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I also do not know how Recreate made me completely OK with picking up these cute animals and flinging them into black holes, poison clouds, or freezing tundras.
The second the match starts in Party Animals, all those cute fluffy corgis, rabbits, kitties, and ducks become my enemies. I will beat them with a bat until
they can’t wake up anymore, and I won’t think twice about it. Party Animals may have made me a monster? I don’t know.

The Gang Beasts-esque wiggly physics mixed with the cute characters makes for a perfect party game of fluffy fighting. —Julia Lee

Related September games you might have missed

45.
</item 37>

<item 38>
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
</item 38>

<item 39>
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
</item 39>

<item 40>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
“We don’t need the distractions of Vegas, there’s enough for us to do. Vegas had the community split all over the city, which is not convenient to get around.”

Honestly yeah. The psotive vibes were absolutely amazing but PLEASE NOT VEGAS AGAIN.

SEATLE. NATIONAL HARBOR. ANYTHING BUT VEGAS https://t.co/G3eYWwFme5 — Redclaw🦖🔞DinoVtuber (@RedclawDraws) October 24, 2023

Rachel Delphin, chief marketing officer at Twitch, confirmed to TechCrunch that next year’s convention will not be in Las Vegas, but couldn’t disclose where it
would wind up. Twitch hosts two conventions every year: one in Europe and one in North America. TwitchCon Europe has taken place in Berlin, Amsterdam and, most
recently, Paris. Twitch has hosted its North American events throughout California, including in San Jose, Long Beach and San Diego.
</item 40>

<item 41>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
’s most extreme right-wing stories.

There was plenty to write about: An election marred by disinformation, the bubbling culture wars and, most helpful for a media company missioned with ending the
Chinese Communist Party, a pandemic originating from China provided endless opportunities for takes that aligned with hawkish conservatives and conspiracy
theorists.

The Epoch Times was early to lay blame on China for Covid — labeling it the “CCP Virus” in its coverage. (The origin of the outbreak is unknown; the best
evidence still points to natural transmission from an animal market.) China’s documented handling of the virus, including withholding information from
researchers, a crackdown on whistleblowers and an authoritarian public health response, added credibility to The Epoch Times’ unproven claims.

“The dynamic for The Epoch Times changed in 2020, partly because of their criticism of China around Covid,” said A.J. Bauer, an assistant journalism professor
at the University of Alabama who studies conservative media.
</item 41>

<item 42>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The gameplay didn’t just help me stick with the game, but instead allowed my excitement to bubble over every time I took on a new mission. —Ana Diaz

15. Cyberpunk 2077: Phantom Liberty

Developer: CD Projekt Red

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Like the best DLC, Phantom Liberty does as much to expand on the base game as it does to reframe it. Alongside the sweeping Patch 2.0, which revamped Cyberpunk
2077’s role-playing progression systems, improved its enemy AI, and course-corrected a litany of other details, Phantom Liberty also adds a whole new district
to the dystopian world of Night City, complete with its own spy-thriller storyline.

The resulting Cyberpunk 2077 is not an entirely different beast than the one that was released in 2020, but it is a more evolved one.
</item 42>

<item 43>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Critics on both the right and the left described the launch as a disaster.

Conservative organizations have proven especially out of their depth when facing the wrath of extremely online social media users, who mobilize trolling for
social justice. In 2020, TikTok users reserved hundreds of tickets for a Trump rally and never showed up, leaving the president to face swaths of empty seats.
When a Texas anti-abortion group opened an anonymous tip form to enforce the state’s ban on abortion after six weeks, Gen Z activists flooded the site with
Shrek porn. This year, TikTok and Twitter users shut down the Missouri attorney general’s tip form for reporting clinics that provide gender-affirming care.
Within days of launching, the site was spammed with fanfiction, satirical anecdotes about kids getting “transed” and fanfiction. The attorney general’s press
secretary blamed the site’s downfall on activists “hacking the system.”
</item 43>

<item 44>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
So we can contribute to the growth of Meta Quest, and I’m excited about that. If someday there are 500,000 or 500 million VR headsets, Roblox will be a huge
part of it, but I think we’re not in the position of predicting the growth of any hardware device.

What about AR? So not fully immersive, but AR glasses.

AR is also super interesting, right? Is the future going to be mixed reality? Is the future going to be lighter weight, less overlaid type stuff? Is the future
ultimately going to be some of the vision of some of the companies that have been started? Someday, I think I wrote a blog post about it 10 years ago, we will
have full overlay, whether it’s contact lenses, and it’ll be lightweight and all of that. I think AR is very interesting when we think about immersive 3D
communication because there’s communication where we’re simulating this world and we’re sitting here together.
</item 44>

<item 45>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
Julia Corcoran, a licensed clinical psychologist and board-certified coach, who is currently serving as the director of clinical strategy and experience at
Modern Health in San Francisco.

The challenge isn’t exclusive to Zoom; other videoconferencing platforms can have the same effect.

The pandemic's effect

With the COVID-19 pandemic, Zoom and other videoconferencing platforms "exploded in popularity," said Dr. Carl Nassar, PhD, a professional counselor based in
Denver, Colorado.

"We all found ourselves at home looking at the people we worked with, the people we went out for drinks with and the people in our extended family on a computer
screen," he told Fox News Digital.

WORKERS FIRED ON ZOOM: HERE'S HOW TO NAVIGATE A 'DEVASTATING' EXPERIENCE AND COME OUT ON THE OTHER SIDE

"Our work went virtual, our social life went virtual, our doctors' appointments went virtual, and even our intimate relationships sometimes went virtual," he
said.
</item 45>

<item 46>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
Elizabeth Harper, editorial director of the longtime dedicated World of Warcraft news site Blizzard Watch, told TechCrunch that Blizzard actually reluctantly
launched the old-school version of its game in response to demands from its own community.

“Before WoW Classic originally launched, third parties were already running their own versions of ‘classic’ servers,” Harper said. “Game mechanics and class
balance were extremely different then, and there was a lot of nostalgia for the community that existed back in the day.”

While Fortnite players, like WoW players, have a ton of nostalgia for the older version of the game, its maps were comparably simple and difficult to traverse.
For players accustomed to gaming’s modern quality of life improvements, old games can feel sparse and clunky if not reimagined outright.

“WoW Classic has been a runaway success, and fans can’t get enough of re-releases of classic content, devouring each expansion and raid tier as they’re rolled
out.
</item 46>

<item 47>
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
</item 47>

<item 48>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
The gaming industry, which likes to boast about how much money it makes in comparison to other forms of entertainment, is laying off workers nearly every week
at top studios. Meanwhile, the overall gaming market is shrinking. The cracks in the system that produces and promotes big-budget games are getting hard to
ignore.

“I wouldn’t trade it for the world,” Tenney said in his goodbye video, which is overflowing with footage of esports casters and viewers in awe of his Fortnite
plays.

“I’ve been doing this since I was a kid, man,” he continued, shaking his head. “I feel like my childhood and even some of my adulthood kind of flushed away. I
feel like this is the end of the journey, man.”
</item 48>

<item 49>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Within all that were families, often two or three generations, sharing in a mutual love of Pokémon.

The results speak for themselves. In recent years The Pokémon Company has recorded record profits and revenue, while the games, anime, and TCG are more popular
than ever, with both new mainline Switch entries selling over 20 million copies. The phenomenon of growing out of Pokémon is no longer a concern. Even if young
kids stop playing the video games as they grow, that doesn’t mean they won’t still engage with this world via other means. Nor does it mean they won’t introduce
their own children to the series in the future.

PokéTsume is a series that’s only possible because of a reinvention of what Pokémon can be. While, in reality, it’s a mostly light, inoffensive promotional tool
to sell games (it’s no coincidence the second episode has a scene of a young kid playing the latest entries in the series on his Nintendo Switch), it represents
everything the franchise has aimed to be in recent years.
</item 49>

<item 50>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
Burrow’s End is a really fun season of Dimension 20. And I say fun because Aabria’s taking us to this wonderful Secret of NIMH, Watership Down — there’s a
certain subgenre. And we find in Dimension 20 that we have our most success when we get specific. It’s not just fantasy, it’s Game of Thrones meets Candyland.
It’s not just a mystery, it’s noir, or it’s Agatha Christie — which is actually two of the Side Quest seasons we’ve done, one of which Sam was a player in. It’s
about getting specific with the comparisons that you’re reaching out to and where you’re drawing inspiration from.

“Cute little critters” is a quite broad, fantastical storytelling genre — within that there’s a subgenre of perhaps the darkest and most grim stories ever told.
</item 50>

<item 51>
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
</item 51>

<item 52>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Influencer marketing agencies on both ends of the political spectrum are ramping up their recruitment faster than the Federal Elections Commission can regulate
the industry. This year, the conservative agency Influenceable has been recruiting Gen Z creators to rally behind far-right politicians and parrot GOP talking
points, without disclosing their pay. The tactic irked some Republicans, the Texas Tribune reported, including a Texas state representative who called for an
investigation into the company.

Given the resistance to Republican politicians in online spaces that attract young people, it’s unsurprising that candidates may rely on shadowy agencies like
Influenceable to do the work for them. Republican politicians have a reputation for botching even the most straightforward digital campaigns. In May, Florida
Gov. Ron DeSantis launched his presidential campaign on Twitter Spaces in an audio conversation with Elon Musk. The conversation started late and was so riddled
with technical issues that it ended after just 21 minutes. Critics on both the right and the left described the launch as a disaster.
</item 52>

<item 53>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Ray reassured me that I was not crazy. Google results today do feel different from how they felt just five or six years ago for two major reasons. The first was
Google’s response to the disinformation panic around the 2016 election, which involved questioning the notion that the most reliable information could be chosen
by a form of popularity, meaning how many links a site received from other sites. As a result, the algorithm seemed to change its approach to links, especially
when it came to news and sites offering legal, financial, or health advice, and instead paid more attention to what Google came to call E-E-A-T: experience,
expertise, authoritativeness, and trustworthiness.

“E-E-A-T has had a pretty big impact on what types of results you see,” Ray told me. She’s done extensive (and fascinating) research around how certain sites
have fared under these new guidelines: Urban Dictionary, down! Mayo Clinic, up! Some people consider EEAT part of what’s making results better than ever.
</item 53>

<item 54>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
It was all live-service games like League of Legends and Fortnite.

In 2011, when Twitch first launched, content creation wasn’t fully a career and people still uploaded their photos to Facebook. Normal, everyday teens weren’t
yet decrying the hungry maw of the internet, and the generational shift toward work-life balance hadn’t yet taken hold. Twitch happened at the exact right time,
benefiting from a cadre of optimistic young users who grew up on the internet, happy to give away as much of themselves as they could. They didn’t even realize
it was happening, in many cases, and they couldn’t imagine the unsustainable system it would go on to create. People were just having fun.

Things have changed since then. Twitch has crowned millionaires, like Félix “xQc” Lengyel, who wear thick diamond chains around their necks while streaming. At
the same time, viewership is dropping after years of platform growth that was partially bolstered by the COVID-19 pandemic, all while top creators are streaming
less.
</item 54>

<item 55>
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
</item 55>

<item 56>
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream (TechCrunch, 2023-09-30T00:13:12+00:00)
It’s making people money and it’s helping them in the worst economic depression we have ever seen.”

That’s not to say that Ice Poseidon’s stream didn’t affect her.

“I broke down in tears,” she continued. “I was like, now I’m part of this website that has pieces of shit running fucking wild and there’s nothing I can do
about it, and I refuse to go back and make pennies on Twitch.”

As a creator who’s been working in the games industry for more than a decade, Kelly said she’ll continue making content wherever she can make money, because her
chronic health conditions prevent her from returning to in-person hosting and coaching. She experienced “just as much abuse” as a woman on Twitch, and isn’t
optimistic about other livestreaming platforms like Rumble or YouTube. Kelly added that in its early days, Twitch was just as unmoderated and violently
misogynistic as parts of Kick are today.
</item 56>

<item 57>
The obsessive tormenter who made professors’ lives miserable (The Verge, 2023-10-25T13:00:00+00:00)
Resources might also involve paying for services like DeleteMe, which scrub the web of their private information, like home addresses, and providing more
training for staff on online abuse, especially at a time when funding agencies are increasingly asking researchers to do more public engagement. Accessibility
to academics online, she added, has only heightened their visibility and vulnerability. Professors use Twitter, now known as X, and Facebook to collaborate and
connect with researchers in their field. Some also use TikTok or Instagram to promote their research. “It’s not really possible anymore to be an active member
of your research community without being on social media,” O’Meara said. Yet existing workplace harassment policies have yet to figure out how to prevent or
protect faculty and staff from abuse, she explained, especially if the culprit is not someone under the authority of the institution. This reality leaves those
of us who teach feeling pretty helpless, vulnerable, and always at risk of being threatened or harassed with little recourse available.
</item 57>

<item 58>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
As far as games go, there are probably very few out there that require such a strict fidelity to the road laid out before you, but City of Winter uses this
structure to facilitate the kind of deeply resonant character arcs and development that many role-players crave in their games. An astoundingly complex game,
bringing your best stories to the table will leave you with a sense of loss and belonging that seem to walk together, hand in hand.

Dead After Dinner

Jason Morningstar, owner, creative director, and lead designer at Bully Pulpit Games

Jenn Martin’s game Dead After Dinner combines the relentless procedural revelation of For the Queen with Knives Out-style murder mystery, and it is endlessly
hilarious. Everyone is part of a miserable family stuffed with resentment, somebody is getting killed, there will be uncomfortable questions, and a murderer
will definitely be revealed. Or will they? Dead After Dinner is a truly pick-up-and-play murder mystery that will delight you and your scenery-chewing friends.
</item 58>

<item 59>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
After more than a decade of going on and on about the “board gaming renaissance,” it’s safe to say that tabletop role-play is finally having its moment in the
spotlight. But while Dungeons & Dragons’ OGL fiasco has clearly lit a fire under many players eager to make a change, the fact of the matter is that a sizeable
cohort of writers and designers have been toiling away at excellent games for years now. Their tireless efforts have yielded a bumper crop of excellent, some
might say genre-defining, TTRPGs. Just like board games, a few modern classics have also cropped up: Look no further than The Quiet Year and The One Ring, both
making their second appearance on this list.

Just as before, Polygon asked nearly two dozen writers, designers, presenters, actors, and personalities from around the world of tabletop gaming to share with
our readers the TTRPGs that made an impact on them and their players this year. Here’s what we found.
</item 59>

<item 60>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
But his ascent was a complicated one that reflected many of gaming’s biggest growing pains during the influencer era. Tenney came up as an early Fortnite
esports champion; we now know that esports is a bubble that’s burned millions of dollars. Tenney rode a Fortnite wave that raised billions of dollars for Epic
Games; a few years later, the publisher laid off 830 of its employees. When Tenney blew up, everyone was salivating over Drake and what his livestream
appearance signaled for Twitch’s future; now both the rapper and many of the platform’s stars are better known for promoting gambling over hits. Tenney spurred
headlines after joining FaZe Clan, a gaming lifestyle brand so lucrative it was endorsed by celebrities like Snoop Dogg; FaZe Clan is now an infamous penny
stock that tried to rip him off, Tenney says.

Where all these disasters converge is Twitch, the livestreaming platform that’s home to over 30 million daily viewers.
</item 60>

<item 61>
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
</item 61>

<item 62>
With Amo, the founder of Zenly wants to make social apps social again (TechCrunch, 2023-11-19T12:07:20+00:00)
“The [World Health Organization] now calls it the loneliness epidemic. And if they say that it’s an epidemic, it’s because it’s actually infectious. In other
words, if you’re isolated, your loved ones are too because you’re unreachable. So during the two hours you’re on TikTok, they have no one to talk to,” Martin
told me.

“And at the same time, the human needs that the social consumer space can fulfill are no longer covered by these products, whereas they used to be,” he added.
“In the early days of Facebook, I don’t know if you remember, profiles were sort of a mash-up. There were drawings, games, photos, text. You’d write long
comments, it could be a poem . . . And on the other hand, it was a reminder that you mattered to these people.”

According to him, the current generation of social networks are very passive.
</item 62>

<item 63>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Meanwhile Sophie, who was named Ubisoft's content creator of the year, told the BBC she "just wants the games to win".

"We want everyone to be able to play video games that they want to play, we want them to be accessible for everyone," she said.

"Obviously, we're going to have our opinions, but if the end result is good games, that's fine with us."

This Instagram post cannot be displayed in your browser. Please enable Javascript or try a different browser. View original content on Instagram The BBC is not
responsible for the content of external sites. Skip instagram post by cadaea Allow Instagram content? This article contains content provided by Instagram. We
ask for your permission before anything is loaded, as they may be using cookies and other technologies. You may want to read Meta’s Instagram cookie policy,
external and privacy policy, external before accepting. To view this content choose ‘accept and continue’. Accept and continue The BBC is not responsible for
the content of external sites.
</item 63>

<item 64>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Only the occasional tweets. Meet @Vivek Ramaswamy ♬ original sound – GenosPicks

Establishing himself as the millennial politician who’s cool enough to use TikTok but anti-woke enough to play in the divisive culture war isn’t working in
Ramaswamy’s favor, though.

His account, which has amassed over 50,000 followers in the weeks since he joined, has been barraged with comments either criticizing his positions or trolling
him. He’s been the butt of Gen Z’s relentless comments about getting off to his content (the top comments on his videos are consistently jokes about edging). He
also incited the wrath of witchtok creators, who filmed themselves casting hexes upon him and other conservatives.

Ramaswamy is raking in TikTok engagement — even if it’s not how he intended — but Democrats are still dominating the Republican party in digital strategy.
Ocasio-Cortez’s Instagram Stories garnered her nationwide popularity when she campaigned in 2018, reaching further than her local constituency.
</item 64>

<item 65>
Twitch is the best way to watch sports, when you can actually watch sports on Twitch (Polygon, 2023-10-20T17:30:00+00:00)
Organizations like the NBA, the NFL, and the UFC have their own Twitch channels where they promote and share content. For instance, the UFC runs watch-along
streams hosted by former mixed martial artist, boxer, and kickboxer Jens Pulver.

Polygon is celebrating TwitchCon 2023 with a package of stories covering streaming trends and news from the show. Check it out!

In recent years, Twitch has introduced a TwitchSports channel as well as a stand-alone sports category to help users find live sporting events and
sports-related content. On the stand-alone sports category page — which, as of publication, has 2.7 million followers — users can find creators commentating and
analyzing various sports, reaction and watch-along streams, some live sports feeds, and streams of creators playing sports video games. Take a look and you’ll
see everything from motorsports and soccer to tennis, volleyball, and even pickleball.

EnterpriseAppsToday reported that in 2023, Twitch’s “Sports” category registered around 8 million hours of watch time.
</item 65>

<item 66>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
The study authors concluded that digital engagement – whatever the device – protects the brain. These findings reflect earlier studies that discovered that
older people who made active use of technology were less likely to get dementia.

Dr Eamon Laird, researcher in health and ageing at Limerick university, agrees that we should be encouraging older parents to try new things. And the further
out of their comfort zone they feel, the better. “It’s always good to keep the mind active and fresh,” he told me. “New challenges can help build and maintain
new brain connections and can be good for brain and overall health.”

If older people use technology to keep in touch with extended family and friends, that’s a double whammy. When my 84-year-old mother recently joined Instagram,
she not only expanded her grey matter but she also found an effective means of staying in touch with her grandchildren.
</item 66>

<item 67>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Right now, the current plot is about the centralization of discourse on a few corporate platforms. The rise of the platforms brings potential to network
democratic uprisings, as well as buoy authoritarian leaders through post-truth memes and algorithms optimized to dish out anger and hatred. This is a more
challenging story to narrate, because the setting is everywhere. The story unfolds in our bedrooms while we should be sleeping or waking up, filling the most
quotidian moments of waiting in line in the grocery store or while in transit. The characters are us, even more intimately than with climate change. It makes it
hard to see the shape and meaning of this story. And while we are increasingly aware of the influence that shifting our media and social lives onto big tech
platforms has on our democracy, less attention is devoted to the influence this has on our ability to respond to climate change.

Think about these three forces meeting — climate change, authoritarianism, the Internet. What comes to mind?
</item 67>

<item 68>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
All that, and it fits in my pocket.

What Dust Remains

Danny Quach, Digital Thiccness, TTRPG writer, designer, and performer

Despite my generally sunny disposition, big smile, and boisterous laughter (as well as being deemed the internet’s emotional support himbo), I love all of my
emotions — the good, bad, and ugly. I love emo/screamo/post-hardcore music and exploring the darkness through lyrics. I love the gothic and macabre, finding
comfort in losing something you once had. I love horror movies and the inherent queerness of being an outcast being pushed to their limits. And I love games
that explore themes of melancholy and loss. Enter: What Dust Remains by 2022 Diana Jones Emerging Designer award winner Bianca Canoza — aka Momatoes.
</item 68>

<item 69>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
“It was a huge demand to come back. I think fandoms have grown in that time period, just the fervor around specific creators that was totally and wholly
different than we’d seen before,” Delphin said of last year’s TwitchCon. “And the creators themselves had also absolutely exploded. It used to be that you’d
come to TwitchCon, be the biggest creator, and you could walk around pretty freely. Now it’s huge, it’s a whole different kind of apparatus to manage.”

Attendee feedback is clear: Next year’s convention, wherever it is, needs to have more accessible third places.

The third place is a sociological term that refers to a physical space that isn’t work or home, where people can socialize without the obligations of
productivity. If you can hang out there, it’s a third place. During the pandemic, virtual communities served as ad hoc third places in lieu of coffee shops,
bookstores and gyms. Twitch, which saw exponential growth during the pandemic, was one of them.
</item 69>

<item 70>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
Twitch, which saw exponential growth during the pandemic, was one of them. Last year’s San Diego-based TwitchCon, for all of its faults, took place in a
walkable city abundant with nearby places to hang out, allowing attendees to bond, network and interact outside of the convention center. There’s no shortage of
third places in Las Vegas, but for many TwitchCon attendees, nightclubs and casinos aren’t accessible alternatives to San Diego’s more casual venues.

Moni, a streamer working in games tech who goes by Monistreams, expressed her frustrations in a recent post on Twitch’s feedback forum UserVoice.

“They do a really good job of preparing content, it truly feels like a celebration of the community and streamers,” Moni said over a Discord call. “That’s their
selling point. It is a celebration of streamers and their communities.
</item 70>

<item 71>
VTubers have reached their inevitable conclusion (Polygon, 2023-10-19T16:01:50+00:00)
Twitch has always allowed for various forms of expression, so it was no surprise when VTubing found a home on the platform, quickly gaining popularity among
English-speaking audiences in 2019. Since then, the novelty of avatar-based content may have worn off, but the format has stuck around. And VTubing agencies,
which continue to introduce new talents and offer one of the more financially secure methods of pursuing this sort of content, are still holding on in an
attempt to harness new talent.

VTubing exploded onto the wider North American and European markets when Cover Corporation launched the English branch of Hololive Production in 2020.
Hololive’s English debut saw the introduction of long-standing talents in the English community, such as the extremely popular Gawr Gura (the most subscribed-to
Hololive talent to date) and Ninomae Ina’nis. Even high-profile content creators like Pokimane pivoted toward using digital avatars weeks after Hololive’s first
generation of English talents debuted.
</item 71>

<item 72>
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
</item 72>

<item 73>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
I played a one-shot with some friends I was reconnecting with and we mostly group game mastered. We played a gang of messy screw-ups who didn’t hugely get
along, my character had traded her old gender to the fae over the summer, and we tried to investigate a potential monster hunter, a NPC most of our characters
found too cool to talk to. There was a gag about someone doing a club remix of “Danny Boy” at a memorial service and the group chat with those friends is still
named “Danny Boyz (The Pipes, The Pipes).”

Mörk Borg

Jasmine Bhullar, writer, content creator, executive producer of DesiQuest

Of the games I delved into this year, although several afforded hours of entertainment, I felt myself repeatedly returning to one in particular. Although Mörk
Borg was released in 2020, it was only in 2023 that I happily stumbled upon it and was able to somehow get a table together to run a game.
</item 73>

<item 74>
VTubers have reached their inevitable conclusion (Polygon, 2023-10-19T16:01:50+00:00)
“Let people fail and still have that opportunity for growth in the future. More risk-taking and trying to branch out in other ways instead of simply just
streaming or following preestablished methods.”

According to both of the people we interviewed for this story, this is an agreed-upon sentiment — that to prevent further stagnation, this not-so-niche form of
content creation needs to reinvent itself and allow more freedom to its talents. Time will tell if larger agencies like Hololive (which reported 50% growth in
its 2023 financial report) and Nijisanji will allow their talents to break the mold.
</item 74>

<item 75>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
The most extreme negative outcomes for an acquired indie studio are, of course, layoffs and closures. We saw a lot of these in 2023.

Layoffs

The post-acquisition power dynamic is playing out in public and in real-time. It’s estimated that more than 9,000 people in video games were laid off this year
and the firings affected teams of all sizes. This is a crisis amount of cuts. In 2022, just 1,000 video game jobs were lost, according to layoffstracker.com.

The Embracer Group provides the clearest example of rampant, surprise layoffs in 2023. Embracer has spent the past few years acquiring prominent midsize
studios, including Gearbox Software (Borderlands), Crystal Dynamics (Tomb Raider), Eidos-Montreal (Deus Ex) and Square Enix Montreal (Deus Ex Go).
</item 75>

<item 76>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
You play as a broody Clive Rosfield, a young man whose life’s work is to protect his little brother, Joshua. The story begins when Clive’s life takes a turn for
the worse and he vows to destroy the monster who ruined his and his family’s legacy.

Developed by Creative Business Unit III, Square Enix’s internal team behind the MMORPG Final Fantasy 14, 16 leans into patchwork territories of fantasy genre
fare. There is palace intrigue, a whole lot of sex, and endless war between nations. But the developers then sprinkle in Final Fantasy elements like mother
crystals, dazzling kaiju fights between summons (known as Eikons in this iteration), and of course, Chocobos.

The quality of the story in this long and linear character-driven RPG waxes and wanes, but the action combat is among the best I’ve ever played. The gameplay
grips you from the very beginning as Clive smoothly dashes, parries, and swings his giant sword and varied magic with a dazzling amount of style.
</item 76>

<item 77>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The Quiet Year

Em Friedman, associate professor of English at Auburn University and Polygon contributor

Look, The Quiet Year appeared not once but twice on last year’s roundup, I know. Jay Dragon praised its elegance and Keerthi Sridharan noted the way their game
group used it as a prologue (as Friends at the Table and The Adventure Zone have popularized), and it’s a standard early on in my TTPRG class. But for me it was
the standout game of this year because after running it for my niece (then 4) and nephew (8), my nephew asked that I run “the skulls game” for his entire class.
While not intended for a dozen grade schoolers, it turns out the mechanics of The Quiet Year — which ensure everyone gets to have their turn unimpeded by the
commentary of others, ritualizes dissent and discussion, as well as having a glorious sheet of blank paper to draw the zombie chicken monster friend of your
dreams — turned out to be a perfect framework to imagine how to work together.
</item 77>

<item 78>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Welcome to Startups Weekly. Sign up here to get it in your inbox every Friday.

A few months ago, Alexis Ohanian, the co-founder of Reddit, tweeted that if he could go back in time and do one thing differently when he was building Reddit,
he would have spent significantly less time attending events. Personally I have a different experience — I always regret getting on a plane (or in an Uber, for
that matter) to go to an event. However, as I’m traveling back, I’ve never regretted it: There’s always something magical that comes out of going to an event,
in my experience.

Our TC+ team is not interested in anecdotes, however: neither mine nor Alexis’. So, like the data-driven journalists they are, they surveyed more than 50
founders, trying to figure out whether attending events still makes sense in 2023.

Spoiler alert: There isn’t a real consensus, but there are some really good pros and cons.
</item 78>

<item 79>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
[laughs] Adam Conover, who is one of my dear, dear friends and also remains pretty mixed about digital versus traditional entertainment, he’s not sure where he
wants to fall in terms of those those relative opportunities. He’s like, The thing about digital is you create for yourself a jail, and then you have to live in
that jail forever, because your audience wants that from you, again and again and again. Whereas in traditional media, you have a certain amount of seasons, and
maybe you get canceled, then you move on to something else.

I think Brennan and I both are in jail right now. The way in which we’re lucky is we both jailed ourselves inside anthology series.

Mulligan: Yeah.
</item 79>

<item 80>
VTubers have reached their inevitable conclusion (Polygon, 2023-10-19T16:01:50+00:00)
“I think VTubing content has become kind of stale,” she says. She goes on to mention that a lot of VTubers tend to be boxed into specific kinds of content —
playing Minecraft or popular FPS games like Valorant. “In order for VTubing to continue to grow, VTubers need to branch out and create more content in line with
other influencers,” she says.

“Agencies should allow for talents to experiment, so long as it isn’t hurting anyone”

Mugi says that if VTubers took cues from other content creators and explored options like lore analysis videos or short-form reviews, the scene wouldn’t be as
stagnant. And like other VTubers, Mugi has dreams of going corporate. Already relatively successful, having created her own storefront that hosts collaborations
and merchandise featuring other VTubers and artists, she has auditioned for several major agencies. She says that one agency asked if she would close down her
business if she passed the interview phase and became one of its talents.
</item 80>

<item 81>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
“There [are] these enormous benefits for some people, but there’s also just, like, a lot of it just really grinds you down on both sides of the table,” he said,
referring to game developers and Twitch streamers.

It was inevitable for things like sleep streams, uncapped subathons, and randomly generated AI shows to materialize on Twitch; content creators feel like they
need to keep going, always

The burnout phenomenon has been at the forefront of Twitch’s public image, in large part because it doesn’t spare even the most successful creators on the
platform. Twitch’s most famous woman, Imane “Pokimane” Anys, started streaming while she was still a teen. Then, it was just a hobby. Nearly a decade later,
Anys grew to have one of the most impressive stints on the platform. Late in 2022, however, came a big change. She informed fans she would no longer stream all
day, nor would games be her primary focus anymore.
</item 81>

<item 82>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
What if the Internet actually has connected us, more deeply than we normally give it credit for? What if the we’re-all-connected-ness imagined in the latter
half of the twentieth century is in fact showing up, but manifesting late, and not at all like we thought? We really are connected — but our global body is
neither a psychedelic collective consciousness nor a infrastructure for data transmission comprising information packets and code. It seems that we’ve made a
collective brain that doesn’t act much like a computer at all. It runs on data, code, binary digits — but it acts emotionally, irrationally, in a
fight-or-flight way, and without consciousness. It’s an entity that operates as an emotional toddler, rather than with the neat computational sensing capacity
that stock graphics of “the Internet” convey. Thinking of it as data or information is the same as thinking that a network of cells is a person.
</item 82>

<item 83>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
Jay Peters: Hi. Jay Peters with The Verge. You mentioned walled gardens in terms of PlayStation and Xbox, but I kind of feel like Roblox is its own walled
garden. We see lots of other shared virtual experience apps like Fortnite or Meta’s Horizon Worlds. Is there any chance or any thinking on some kind of
interoperability between all that stuff?

DB: I think there are two types of interoperability. One would just be on valuable items like a pair of shoes from Nike and whether the NFT supports the
interchange. That may not be a 3D graphical technical spec; that may be a little bit more of a cloud ownership spec. I think that this genre is evolving so
quickly to network hundreds of people to have realistic 3D. Are my shoes ultimately made of leather? Do they actually bend and flex? The technology is going to
go so quickly here that any 3D interchange is going to be almost like a five-year-old file format.
</item 83>

<item 84>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Scholars have argued that putting too much emphasis on the platforms can be too simplistic and reeks of technological determinism; they have also pointed out
that cultures like the United States’ and the legacy media have a long history with post-truth. That said, there are certainly dynamics going on that we did not
anticipate, and we don’t seem quite sure what to do with them, even with multiple areas of scholarship in communication, disinformation, and social media and
democracy working on these inquiries for years.

What seems clear is that the Internet is not the connectedness we imagined. The ecology and spirituality of the 1960s, which shaped and structured much of what
we see as energy democracy and the good future today, told us we were all connected. Globally networked — it sounds familiar, like a fevered dream from the
1980s or 1990s, a dream that in turn had its roots in the 1960s and before.
</item 84>

<item 85>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
TwitchCon 2023 was better than last year, but everyone hated Las Vegas TwitchCon felt positive for the first time in a while, one streamer said, but 'we are
positive we don't want TwitchCon to be in Vegas again.'

Compared to the shitshow that went down last year, TwitchCon Las Vegas was largely a success. The problem? Nobody liked Las Vegas.

This year’s TwitchCon appeared to mitigate last year’s crowding issues and concluded without any foam pit tragedies. The fraught relationship between Twitch and
its streamers is on the mend after the company opened the event by announcing that it now allows simulcasting, so that streamers can stream on multiple other
platforms at the same time. Attendees gushed about the overall positive energy at the convention, posting that it “actually feels like Twitch is back.”
Livestreaming competitor Kick “haunted” TwitchCon with its nearby gaming lounge, but that didn’t put a damper on TwitchCon’s good vibes.
</item 85>

<item 86>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Over 5 million unique users accessed Yahoo! Kids every month at this time, all within the series’ core target demographic. In the end, the project proved
successful, with Diamond and Pearl selling one-third more copies than its predecessors Ruby and Sapphire before eventually eclipsing the lifetime sales of those
titles.

Notably, at the time, it was one of the company’s biggest attempts at diversifying the brand since its initial launch. Following the initial multimedia blitz,
and the introduction of a World Championships and competitive circuit for the video games and TCG, the series remained relatively static. At this point, Pokémon
was yet to truly experiment with online distribution and promotion, nor had attempts been made to branch out beyond the series’ core audience and multimedia
properties following the initial surge in popularity.

As such, Pokémon Garden was the first real attempt at expanding the core experience of Pokémon to other platforms and audiences.
</item 86>

<item 87>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
), got every player invested in our characters and each other (even in a group of total strangers), and allowed the whole table to lean into both the strange
and ridiculous nature of life. This year, it was just the kind of joy that I needed.

2023 was a personal tabletop gold mine. We finally got Brennan Lee Mulligan’s first official 5e homebrew; I discovered tabletop meetup hub and game master meat
market StartPlaying.Games, where you can, as I have, hire a handsome Scottish man to D&D dominate you and your friends every week; and I played a ton of my new
favorite party game, As You ’Wich. It’s a dead-simple hand-builder that, for me at least, boils down to convincing your nephews to eat disgusting sandwiches
(hair, mustard, and broken glass on marble rye, absolutely not toasted).
</item 87>

<item 88>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
CAN YOU AVOID END-OF-THE-YEAR CAREER BURNOUT? JOB EXPERTS REVEAL SECRETS

Corcoran agreed, noting that many report feeling livelier, happier and more active during in-person meetings.

"Because video platforms artificially limit our perspective, we miss the cues we’re used to from live, in-person interactions," she told Fox News Digital.

"As social beings, we’re highly attuned to these cues, and it takes more work for us to look for and process them in the virtual environment, leading to the
fatigue we experience."

Even beyond the workplace, Elliott noted that people are using video in more personal contexts than ever before, such as sharing reels on social media and
calling loved ones on FaceTime.

"Because video platforms artificially limit our perspective, we miss the cues we’re used to from live, in-person interactions."

"This can further exacerbate the problem if you're already spending a significant portion of your day on Zoom," he said.
</item 88>

<item 89>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
What’s more, Larian had two years of player feedback with which to build its new masterpiece. That masterpiece launched in August, and it garnered the kind of
attention that catapults a game from niche interests to widespread acclaim.

Old CRPG fans finally came home, the Mass Effect generation has discovered a new kind of RPG to sink its teeth into, and D&D fans have found an exceptional
digital version of their beloved tabletop game to play alone or with their party in co-op.

Like a good DM, Baldur’s Gate 3 teases out story beats that feel personal to you, cleverly luring you into experiences that seem like they wouldn’t make sense
in anyone else’s campaign. Every act delivers quiet, memorable character moments and anxiety-inducing battles. All of these situations feel organic, allowing
Baldur’s Gate 3 to replicate, perhaps as closely as a video game can, Dungeons & Dragons’ best feature: the intoxicating sense that anything could happen at any
moment.
</item 89>

<item 90>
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
</item 90>

<item 91>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
What difference does it make if something scores highly on some arbitrary rubric if it doesn’t resonate with the people in your community? And so I look at
year-end lists like these as a kind of menu, boards of fare that clever game masters can use to pick just the right flavor for a given table.

For me this year was all about reconnecting with the other dads in my neighborhood after years spent locked inside during the pandemic. I spun up a Discord that
we used to organize friendly games of Call of Duty’s DMZ mode, organized a few visits to the local brewery to catch up make new connections, and generally just
tried to get awkward, middle-aged men accustomed to seeing each other socially again. One night I decided to bust out Twilight: 2000, and it was an instant hit.

Twilight: 2000 is a game about surviving in the aftermath of a fictional nuclear conflict in the heart of Europe. It’s an alternate history where the Cold War
went hot, swallowing up an entire United States Marine division.
</item 91>

<item 92>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
As we donned Samus’ suit and explored strange planets, aggressive alien lifeforms could now get right in our faces, forcing us to dodge, strafe, and roll (in
morph ball form, naturally) using all three dimensions. No longer would we sit back and watch as Samus dipped her toe into a pool of lava; in first-person, as
molten fire spread over our visor, we’d really feel the pressure to find that Varia Suit upgrade. And perhaps most importantly, from behind Samus’ visor, we
gained the ability to scan our enemies and environment, collecting and translating logs from the long-dead Chozo aliens who once inhabited these now-hostile
places.

The world of Prime is harsh and unrelenting. (Save points will, at times, be quite far from one another.) But it’s worth buckling down and pushing through the
pain points to discover this world’s secrets. —M. Myers

18.
</item 92>

<item 93>
Diablo 4 season 2’s biggest draw is its quality-of-life updates (Polygon, 2023-10-04T20:01:00+00:00)
Previously, players would have to max out their Renown — which all but required doing nearly every dungeon and most side quests in the game — every season in
order to get all available Skill and Paragon Points. Not only is that not the case anymore, but (unlike with the Altars of Lilith carryover) you won’t need to
first log into a character that’s completed the Renown track in order to propagate that data to the rest of your account. Piepiora told us that all of that data
migration should happen without that extra step in season 2.

This is yet another massive 180 on the Renown system from Blizzard in barely five months’ time. When we asked about the massive shift, Piepiora told us that
players simply weren’t having fun redoing the grind every season, hence the move here (as with the Altars last season) to alleviate the pressure on players to
only play “efficiently.”
</item 93>

<item 94>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
"And this meant a lot of time looking at each other on-screen instead of in person."

Long after the pandemic, many of these habits have persisted.

"This video-ing of each other, it turns out, is far more tiring to humans than actually being together," said Nassar.

"One reason is that our brains are wired for actual in-person interactions, not wired for interactions on the screen."

Impacts of Zoom fatigue

While video calls can be convenient, Elliott warned that staring at a computer or phone screen for extended periods of time can result in negative mental health
consequences .

"Zoom fatigue can aggravate stress, anxiety and burnout among workers," he told Fox News Digital.

"Our brains are wired for actual in-person interactions, not wired for interactions on the screen."

"Some people share that spending so much time interacting on screens makes it difficult to interact in real life."

CAN YOU AVOID END-OF-THE-YEAR CAREER BURNOUT?
</item 94>

<item 95>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
If you have a sober eye and look around at the entertainment landscape at other places that are able to celebrate improv and celebrate spontaneous comedy,
whether on Game Changer or Make Some Noise and things that push the envelope and play with the form — or even, one of my favorite things to do with Dimension 20
is taking improv comedians, who their entire creative life has been around following game, comedic beats, very in that UCB sketch structure, and let them open
their narrative wings and really dip into storytelling in a way they often don’t get an opportunity to do on stage. So on the one hand, yes, very much impostor
syndrome, and Oh, something that nice can’t be true. And then on the other hand, I do recognize the rare air we are breathing with having a space like this, so
that’s really wonderful.

I wasn’t completely certain that you’d slipped some stealth reveals into the announcement video, but I figured it was pretty likely. Which of them are you most
looking forward to?
</item 95>

<item 96>
2023 in social media: the case for the fediverse (The Verge, 2023-12-19T13:00:00+00:00)
There are already a few platforms built on ActivityPub and embracing the ideas of the fediverse. Apps like Mammoth and Ivory are showing the potential for
different user experiences on top of the same data and infrastructure. But so far we’re mostly in the “popular app, but federated” phase of this transition.
(Which is definitely better than “popular app, but blockchain” from a couple of years ago… but not by much.)

So far we’re mostly in the “popular app, but federated” phase of this transition

Mastodon deliberately looks and feels like Twitter. (So do Firefish and Pleroma and GoToSocial and others. The fediverse is super into replacing Twitter.)
Pixelfed is Instagram through and through. Lemmy’s features are virtually all ripped straight from Reddit. Almost everything in the fediverse is a one-to-one
competitor to an existing platform: PeerTube to YouTube; Friendica to Facebook; BookWyrm to Goodreads; on and on it goes.
</item 96>

<item 97>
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
</item 97>

<item 98>
VTubers have reached their inevitable conclusion (Polygon, 2023-10-19T16:01:50+00:00)
Brands, too: Remember the Tony the Tiger VTuber in August of 2022?

Many creators that jumped on the trend have since stopped using their avatars, but at the start of the COVID-19 pandemic, there was a large increase in VTubers
on Twitch and other streaming platforms, like YouTube, as models and equipment became more accessible to the general public. Twitch has since gone on to
highlight a wide variety of VTubers through its VTuber Takeover promotion, which most recently ran in August. Twitch also reported that VTubing-related content
on the platform shot up by some 350% between January and August 2022. Despite this, some have argued that the VTubing bubble has all but burst.

Polygon is celebrating TwitchCon 2023 with a package of stories covering streaming trends and news from the show. Check it out!

“I do feel that VTubing has become less novel as the market has become more saturated,” says a streamer with agency Nijisanji who is not approved to speak
publicly.
</item 98>

<item 99>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Some people consider EEAT part of what’s making results better than ever. Others see it as a form of censorship, disproportionately affecting right-wing
perspectives. Not every search query takes EEAT into account; Google has described heightened concern over sites that could impact safety, happiness, and the
ability to be an informed citizen. But the point that really hit me was that for certain kinds of information, Google had undone one of the fundamental elements
of what had made its results so appealing from the start. Now, instead of wild-west crowdsourcing, search was often reinforcing institutional authority.

You can’t just be the most powerful observer in the world for two decades and not deeply warp what you are looking at

This felt complicated at best. When it comes to health and wellness, for example, quackery is often in the eye of the beholder. Everyone knows someone who has
struggled with the limits of Western medicine. So much of the original draw of the internet was the opportunity for outlier voices to be heard alongside
established experts and elites.
</item 99>

<item 100>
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
</item 100>

<item 101>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Cannot recommend enough.

The Monster Overhaul

The Monster Overhaul, by Skerples, reimagines not just the monsters, but the very notion of what a bestiary can and should be. The book is divided into 20
categories, each containing 10 critters that hew to a theme. The categories are unusual: There is “Dragons,” of course, but also “Summer” and “A Wizard Did It.”
“Summer” monsters include the Froghemoth and Pyromancers. Some of these may sound similar to classic D&D monsters, others are entirely new. Tables galore help
build and flesh out encounters. “Summer” has a set of generic swamp hexes; other entries have lairs and dungeons. There is an entire flowchart table for
populating a megadungeon. Every page of this book is designed to make the reader think about monsters, how to make them feel new, or to recontextualize them, or
to simply subvert player expectations.
</item 101>

<item 102>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I played Marvel’s Avengers, too, and this isn’t that. It might seem like it’s going to be at first, because Midnight Suns makes the grave error of introducing
Iron Man and Doctor Strange as its tutorial characters, and these two might just be the most irritating characters in the entire video game. (I have beaten the
game, so I am allowed to make this call.) You must press on and give Midnight Suns time to win you over. Because it has so, so much more to offer than it may
appear in its first few hours.

Picture the romance and humor of Fire Emblem: Three Houses, combined with the high-stakes tactical battles of XCOM 2 — that’s what Midnight Suns becomes in its
mid-game and endgame. It’s a card-based strategy game, and each hero has their own customizable deck. I started off favoring Captain Marvel, Magik, and Blade,
simply because their moves and hilarious dialogue kept me entertained, but I soon realized that every single character has something exciting or unexpected to
bring to the battlefront.
</item 102>

<item 103>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Players take on the role of soldiers and other hangers-on just trying to make it out alive. The heady mix of dice-driven gunplay and a playing-card-style
encounter creation makes it easy to run. But the fun begins even before that with character generation, which uses old school randomized tables to simulate an
entire military career. If you’re looking to get your video gaming buddies around the table for something that doesn’t require a headset or shouting down
pre-teens in a glitchy public lobby, the all-inclusive starter set comes highly recommended.

Project ECCO

It’s a near-impossible task to get a consistent group together, so solo TTRPGs have become my primary method of gaming. However, the barrier for me is finding a
game with a balance of narrative and mechanics that isn’t overwhelmingly crunchy, but also isn’t open-ended to the point of choice paralysis. For me, Project
ECCO found that balance.
</item 103>

<item 104>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
It is not as much of a heroic power fantasy as D&D 5e or Pathfinder, but neither is it as minimalist as many old-school games. With fickle gods, mutating
magics, lucky scoundrels, and ferocious fighters, DCC feels like playing through a Bal-Sagoth or Eternal Champion song. It’s also easy to pick up if your group
has any experience with D&D’s third edition or Pathfinder. DCC rocks! Its focus on simple, impactful rules was a core design inspiration for the (almost
system-neutral) Survivalist’s Guide to Spelunking for 5e, a book I wrote with Douglas Niles and Stephen Yeardley. It warms my heart to know that DCC authors,
judges, and players use the book as well!

Dungeons & Dragons

Mike Haracz, corporate R&D chef and host of Heroes’ Feast

I’m lucky enough to be in the seventh year of a homebrew Dungeons & Dragons campaign, one I play with friends locally in the Chicagoland area.
</item 104>

<item 105>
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
</item 105>

<item 106>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
If anything, Ohanian credits Twitter (now called X) with coming up with the best system for moderation so far.

“Community Notes, I personally think is a good — it’s the best measure I’ve seen yet. And frankly, I wish we had thought of it first,” he said.

Still, he called out the notion that a platform, like X, can be a town square.

“The public square [analogy]…falls flat. Because if that then implies that it’s a public square, which means like, what? a town or a city? If you’re the person
in charge of it, you’re the mayor. But there’s no democratic election,” Ohanian pointed out. “You’re a CEO. So then you’re like the king? If you want to lean
into the town square thing, fine. Just own it and say, yeah, it’s a town square and I am the infinite dictator, tyrant of it.”
</item 106>

<item 107>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Third-party Reddit app Narwhal says it hopes to survive Reddit’s app purge with a subscription plan.

Apropos “getting together,” Amanda reports that VidCon is still kickin’. For the first time, the conference hosted an industry leadership summit, where creator
economy experts and creators could hash out their grievances with the state of the business and share ideas to make the job of a creator more sustainable. That
makes sense, unlike creators raising venture capital: It’s so eye-wateringly hard to make money as a creator, I’d love to see the pitch that convinces a VC to
cut a check to a creator, with a realistic expectation of a venture-scale return.

Maybe they were hiding behind the sofa?: Sarah reports that Mastodon actually has 407K+ more monthly users than it thought — and it seems like Twitter has a lot
more traffic than Musk said. Still, the peak now is about the same as it was a decade ago, and it’s unclear what the social platform can do to encourage more
growth.
</item 107>

<item 108>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
"All these video-based calls can quickly lead to video fatigue if you're not mindful and take care to protect your mental health and well-being ."

Strategies that can help

Just because a meeting is scheduled on Zoom or a similar video conferencing platform doesn't mean you need to be on video for the call, Elliott pointed out.

"When it makes sense, particularly if it's a large meeting where your input will be less frequent or nonexistent, you might opt to turn your video off from time
to reduce Zoom fatigue," he advised.

The expert also recommended taking adequate breaks away from the computer, even if it's for just a few minutes, throughout the day.

"It can be tempting, but try to avoid looking at another screen, such as your phone, during this break, since you want to avoid swapping one digital toxin for
another," Elliott said.

For those leading a video meeting, Corcoran suggested starting with a quick off-camera stretch break or mindfulness exercise to increase attention and focus.
</item 108>

<item 109>
With Amo, the founder of Zenly wants to make social apps social again (TechCrunch, 2023-11-19T12:07:20+00:00)
I’ve been using the app for a little bit more than a week, and I can already see some trends spreading around the small community of beta users. You can see who
originally created a sticker as it moves around from one wall to another. Some users have put nice shelves so they can neatly categorize everything that matters
to them. A user created a guestbook section on her profile. “If you’re dropping by, please leave a note here,” she wrote.

A few video games rely heavily on the player’s creativity to have fun, such as Minecraft or recent Zelda games. In these games, you can create your own fortress
or build your own vehicle.

And that’s also the main concept behind ID. Amo gives you the creative tools and a limitless Figma-like canvas. Now, it’s up to the community to figure out what
they want to do with it. And the best part is that it doesn’t look like any other social app out there.
</item 109>

<item 110>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Or connections will be pretty bad because we can’t mobilize players together in a single match. There’s all these cascading effects.”

While a Twitch streamer’s livelihood depends on having a steady stream of content, the system taxes them, too. Tenney’s goodbye to his fans was a crushing one,
because the path that led him there was fueled by lost youth and a dream. Over time, the promise of a dream job — get paid to play games! — became corporatized,
and contracts turned things ugly. Tenney said he started feeling trapped, and he didn’t like how much his decisions started being motivated by money. Tenney is
hardly alone here now that Twitch has “grown up.”

“There is inherently [a] vicious and negative cycle for everyone involved, for how live service interacts with Twitch as a medium,” the game developer, who also
spent years as a serious Twitch streamer, says. It’s been years, but he says he’s still recovering from the burnout of livestreaming all the time.
</item 110>

<item 111>
The obsessive tormenter who made professors’ lives miserable (The Verge, 2023-10-25T13:00:00+00:00)
Once the school year ended and the student graduated, my worries about his behavior dissipated but never fully went away. In the online world, other professors
have not been able to move past their own harassment so easily. “Deans and chairs are often unaware at all of how online abuse is actually affecting their
faculty,” Victoria O’Meara told me. “A lot of the attacks — while they may graduate to things like emails or even, in a horrible instance, people showing up on
campus — they often start on social media.” She explained that dealing with harassment on campuses so far has often relied on policing and a more punitive
model. Less attention, O’Meara said, is directed toward the well-being and mental health of the targets of the abuse, the faculty and staff. This, she added, is
an area where universities and colleges can step up. It could begin with having more conversations among faculty members about stalking and harassment and
institutions putting in place stronger digital protections for all employees.
</item 111>

<item 112>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
In June, NBC News identified 35 cases over a period of six years where adults had allegedly used the platform to kidnap, groom or sexually assault minors. The
outlet also found 165 cases where authorities were prosecuting adults for sharing CSAM over Discord or allegedly using the platform to extort young users into
sending sexual images of themselves.

In the aftermath of the report, Discord banned teen dating servers and changed its safety policies to ban the sharing of AI-generated CSAM. It also announced
new rules explicitly prohibiting any other kind of text or media content that sexualizes children. At the same time, the company introduced Family Center, a
dashboard for parents and guardians to keep track of what their teens are doing on Discord.

Discord

“Teens are still in the process of learning about themselves and what it means to be online, and our new safety features are rooted in providing them with
agency on the platform, to give them ways to learn and grow in safe and age-appropriate online spaces,” said Savannah Badalich, senior director of policy at
Discord.
</item 112>

<item 113>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
A serious Twitch streamer who goes live daily or logs a full workday during their schedule will typically play much, much more than the people who are watching
them. Twitch streamers can’t stop; a mere two-day pause might mean losing thousands of paying subscribers. There’s a big incentive to keep up with live-service
updates as well. There’s some FOMO involved; while certain events with special prizes happen yearly, other big occasions, like season finales, only happen once.
But the numbers don’t lie: Your viewership will definitely be impacted by new patches that float the game in question to Twitch’s front page.

“Multiplayer games will start decreasing in viewership after the first week as the launch hype dies down and then it’s a question of how good the game is
perceived to be that will determine its long term fate,” says StreamElements’ public relations director Chase. “With those in for the long haul, viewership
tends to plateau and then spike when new content and patches are released or if it is supported by competitive events.”
</item 113>

<item 114>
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
</item 114>

<item 115>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
For me, Project ECCO found that balance.

A story of time travel and cosmic horror, Project ECCO is easy to get into and relatively quick to play (three to 10 hours per game). Between the hundreds of
narrative prompts, unlocking various time travel “devices” (coins, dice, tarot cards, etc.), and the absolutely stunning layout, this is one of my favorite
TTRPGs, period.

Played in the pages of a yearly planner, Project ECCO hits every beat of a good time-travel story: time loops and timeline divergences, a shady and controlling
Time Travel Agency, and an unknowable cosmic Entity consuming spacetime. As you play, you (literally) burn through the days of your planner, creating an
artifact, marked and changed by the telling of your agent’s story.

For an example of gameplay and a masterfully produced actual play, listen to the Project ECCO miniseason of My First Dungeon with game designer Elliot Davis.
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
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
To its credit, Twitch is receptive to community feedback, and has had to dramatically scale up its conventions as the platform’s usership skyrocketed since the
pandemic started in 2020. Attendees complained that last year’s event, which was the first convention that Twitch hosted in North America in nearly three years,
was overcrowded and poorly laid out. The San Diego Convention Center’s tight hallways couldn’t accommodate so many people, which was worsened by fans flocking
around popular streamers and blocking the flow of traffic.

Attendees also complained that the venue was inaccessible for those using mobility aids, such as wheelchairs and walkers, because of the unmanaged crowds and
unprepared security. In an X thread about the event’s lack of accessibility, attendees said that when popular streamers walked by, swarming fans pushed around
those using mobility aids and nearly trampled them.

Twitch managed to mitigate crowding issues during this year’s convention, a success that Delphin credits to the company learning quickly.

“It was a huge demand to come back.
</item 117>

<item 118>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
Clay Christensen has this concept of jobs to be done. Who are they firing? What jobs are they firing in order to be on Roblox?

I asked this from the point of view of a parent of three kids, the middle of whom — for all intents and purposes, it’s crack when it comes to Roblox. It’s
highly, highly regulated by her parents.

AH: Yeah, how dystopian is this going to be?

DB: Yeah. We’re actually very optimistic. And I think we’re optimistic because, in the specter of social media, there’s a wide range of things that people do on
social media. Some consume a lot of short video content and trigger dopamine. Some are “compare my life with your life and accelerate FOMO.” Some are hopefully
similar to the feeling of, “Well, my kid’s on the phone with their friends. They’re connecting, inventing, hanging out.”
</item 118>

<item 119>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Undeterred, The Epoch Times pivoted to video, specifically YouTube, spending millions on internet-infamous ads featuring Roman Balmakov, a former Epoch Times
delivery person who now hosts the online show Facts Matter. In the ads, Balmakov rails against the mainstream media, communism and the persecution of Trump.

The Epoch Times also revisited a tried-and-true strategy that the original anti-communism newspaper had been built on — free physical copies. Instead of boxes
on street corners, this time The Epoch Times printed and distributed unsolicited special editions of the paper from California to the Carolinas to the U.K. In
Philadelphia alone in 2020, the company mailed 280,000 free copies of its newspaper, “to increase subscription,” according to tax documents.

The aggressive online and real-life marketing campaigns paid off. The group reported $76 million in subscription revenue in 2021, compared to nearly $7 million
in 2019.
</item 119>

<item 120>
2023 in social media: the case for the fediverse (The Verge, 2023-12-19T13:00:00+00:00)
Because everything is based on one set of posts and an open network of friends and followers, new social products can be useful even if you’re the very first
user.

Image: W3C

In the world of ActivityPub, every post everywhere is made up of a sender, a message, and a URL. Every user has an inbox and an outbox for those messages.
That’s the whole protocol in a nutshell. The simplicity is the point: since ActivityPub is not a product but a data format like PDF or JPG, what you do with
those messages, those URLs, those inboxes and outboxes, is entirely up to you.

You could have a Twitter-like app that emphasizes text, or an Instagram-like one with a UI that shows photos first. Your federated YouTube could be full of
everybody’s videos, or you could make TikTok by filtering only for short and vertical ones. You could use a WhatsApp-style messaging app that only cares about
messages sent directly to someone’s inbox.
</item 120>

<item 121>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
You can even wear them as mourning jewelry.

This Pathfinder 2nd edition-compatible setting has been as enchantingly addictive as the fictional ichor that propelled Ourichor into the renaissance era that
the project is named after. While there are only two exquisitely illustrated supplements on creatures and equipment available currently, I recommend those with
a love of the unusual to keep an eye out for more in the years to come, such as the upcoming Paragons of Luminant Age that introduces NPCs and explores their
motives through the four moons.

Marvel Multiverse Role-playing Game

As a role-player, I’ve spent a lot of time looking for a good lightweight superhero RPG. I’ve tried quite a few but had yet to find one that really hit the mark
for me until I tried Marvel Multiverse Role-playing Game. I have to say, I was initially dubious about this game but it has blown me out of the water.
</item 121>

<item 122>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
Attending meetings in pajama bottoms might seem like a job perk, but some remote workers have found that videoconferencing for work isn’t all it’s cracked up to
be.

In the years since the COVID pandemic triggered a spike in telecommuting, many have complained of so-called "Zoom fatigue."

Thought to be coined by Stanford University professor Jeremy Bailenson, the term refers to a level of exhaustion that comes with interacting with others on
camera all throughout the day.

REMOTE WORKERS RESIST MONDAY OFFICE HOURS, BUT BUILDING 'ORGANIZATIONAL CULTURE' IS KEY, SAYS EXECUTIVE

Dr. Kyle Elliott, a tech career coach in San Francisco, defines Zoom fatigue as "incessant tiredness or lack of energy as a result of spending a large quantity
of time on Zoom."

Additional symptoms can include physical tension (including headaches, eye strain and stiffness), moodiness, a sense of disengagement or difficulty
concentrating, according to Dr.
</item 122>

<item 123>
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
</item 123>

<item 124>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Instead, she pivoted to being more of a lifestyle and beauty personality who uploads on short-form platforms like TikTok, if and when she feels like it.

The evolution grew from a similar motivation as Tenney’s. In the video where she explains it all, Anys said that during her time as a full-on Twitch streamer,
keeping up with the “rat race” often meant playing what was popular while being unable to do “basic human things,” like going grocery shopping. How could she,
when streaming all day was the norm and there was always competition around the corner that was younger and more willing to stay live for longer?

It was inevitable, then, for things like sleep streams, uncapped subathons, and randomly generated AI shows to materialize on Twitch; content creators feel like
they need to keep going, always. Barring that, live-service games are always at the ready. In her sort-of-goodbye video, Anys spoke frankly while quickly
scrolling through her entire game history on Twitch. It was all live-service games like League of Legends and Fortnite.
</item 124>

<item 125>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
One commenter complained that transportation between events took as long as actually attending the events.

DinomiteTwins, Twitch streamers who are identical twins and share a channel, commented that the city’s size “put a damper” on how easily they could meet fellow
creators.

“We were in an approved hotel [provided by Twitch] and I met more vacationers, metal workers and brides than Twitch streamers in my hotel,” one of the
DinomiteTwins commented. “A smaller walkable city promotes organic interaction as we are not all taking cabs … It felt like the priority was just being in a fun
place instead of facilitating vendor, creator and community meetups and deepening those ties.”

Third places provide more than just a break from the glare of fluorescent convention center lighting — they’re vital for building community, a sentiment that
Twitch insists is unique to its platform as other livestreaming competitors gain users. Compared to its competitors, Twitch’s robust moderation and slew of
collaboration features does facilitate a closer knit sense of community among its streamers and viewers.
</item 125>

<item 126>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Media theorist Geert Lovink reflects on a 1996 interview with John Perry Barlow, Electronic Frontier Foundation cofounder and Grateful Dead lyricist, in which
Barlow was describing how cyberspace was connecting each and every synapse of all citizens on the planet. As Lovink writes, “Apart from the so-called last
billion we’re there now. This is what we can all agree on. The corona crisis is the first Event in World History where the internet doesn’t merely play ‘a role’
— the Event coincides with the Net. There’s a deep irony to this. The virus and the network ... sigh, that’s an old trope, right?” Indeed, read through one
cultural history, it seems obvious that we would reach this point of being globally networked, and that the Internet would not just “play a role” in global
events like COVID-19 or climate change, but shape them.
</item 126>

<item 127>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Galaxy-spanning faction quests give you plenty to do, but it’s the side quests that really make you feel like the captain in something Star Trek adjacent:
generation ships and superhero hideouts and colonies of clones. There’s good sci-fi here for those willing to make the journey.

It’s true that the game oversold the idea of a galaxy with over 1,000 planets, a number that pales in comparison to the game’s most obvious competitor, No Man’s
Sky. It’s a shame this became so much of the focus thanks to Bethesda’s marketing, because that same focus obscured the absolutely fascinating new game plus
mode at the game’s heart. Consider this: No Man’s Sky is the game that realizes the universe’s infinite number of planets, while Starfield realizes the
universe’s infinite number of possibilities. —Clayton Ashley

33.
</item 127>

<item 128>
2023 in social media: the case for the fediverse (The Verge, 2023-12-19T13:00:00+00:00)
“Not everyone wants to use one product,” he said to my colleague Alex Heath earlier this fall, “and I think making it so that they can use an alternative but
can still interact with people on the network will make it so that that product also is more valuable.” Mark Zuckerberg! Said that! He understands that people
want to feel like their social connections and content belong to them, not to a company that can disappear or pivot or change its ways. And let’s be real: if
Meta can’t build and maintain the One True Social Network For Everybody, nobody can. It’s well past time to try something else.

The only way to see your Facebook posts is to sign up for Facebook’s rules, Facebook’s aesthetic, Facebook’s features, Facebook’s moderation, Facebook’s
algorithm, and Facebook’s business model.

Right now, every social platform is a universe unto itself.
</item 128>

<item 129>
Twitch is the best way to watch sports, when you can actually watch sports on Twitch (Polygon, 2023-10-20T17:30:00+00:00)
Twitch is the best way to watch sports, when you can actually watch sports on Twitch

Share All sharing options for: Twitch is the best way to watch sports, when you can actually watch sports on Twitch

Need a new way to watch sports? Twitch might be exactly what you’ve been looking for.

It’s no secret that fans have historically consumed sports through live events and cable TV, but as media consumption has shifted, many — especially in younger
generations — have sought out sports content on social platforms.

Twitch in particular has become a platform where sports streamers and fans have flocked. During the COVID-19 shutdowns in 2020, athletes and sports leagues
around the world joined the platform to stream video games when live sports were temporarily on hiatus — and years later, some of them are still active. WNBA
player Aerial Powers regularly streams herself playing games like NBA 2K and Apex Legends, while Argentinian former soccer player Sergio Agüero uses his channel
to livestream Kings League and Queens League games.
</item 129>

<item 130>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Triangle Agency

“I laughed so hard my face hurt.” —me, 10 minutes after my first session of Triangle Agency

I love a game with style and a clear, fun point of view, so I’ve been a fan of Triangle Agency since I picked up its player guide in beta form earlier this year
(to prep for writing a published adventure for the game). Written in the form of a cheerful, slightly threatening employee handbook, the Field Agent Manual
guides you through the creation of your supernaturally powered character, then gets you ready for your role finding and containing Anomalies that threaten the
nature of reality. After your team’s morning meeting, of course.

Beyond the style of the materials, though, playing the game was an absolute blast. The mix of mundane life, weird occurrences, and corporate BS created a
fast-paced game experience that was playful and easy to understand (just count those threes!
</item 130>

<item 131>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
Despite the problems with social media and the urgency, in terms of its impact on society, Ohanian believes there’s still some hope. He noted, for example, that
the founders his fund 776 invests in are much smarter and more aware of the issues than he ever was at their age. Perhaps the next platforms will still be
addictive, but in a way that doesn’t “further disrupt democracy,” he mused.

He also believes that after everything on social media becomes so perfectly curated for us, our brains will start to crave things that are not. “I think we’ll
see a rebirth of live gatherings and in-person experiences…the bright side of this is that I hope it then gets us back in touch with our humanity, and the
things that no amount of AI can replace.”

“I want to be an optimist about it,” Ohanian added. “And I think there’s still a path forward but we’re fighting against very, very strong human things.
</item 131>

<item 132>
Twitch is the best way to watch sports, when you can actually watch sports on Twitch (Polygon, 2023-10-20T17:30:00+00:00)
YPulse survey research from April found that 66% of Gen Zers are tuning into platforms like Twitch to follow their favorite sports. “In contrast to the more
spectator-oriented sports watching of earlier generations, Gen Z has evolved the experience into an interactive digital experience through social and streaming
platforms,” says Anastasia Pelot, YPulse’s content marketing manager.

While livestreams of major league games are less common to find on Twitch due to broadcast rights, some leagues — nationally and globally — have experimented
with streaming games in recent years. The NBA signed a deal with Twitch in 2017 to stream minor league games while giving fans the chance to interact with each
other. The two also teamed up in 2019 for a separate deal to exclusively stream USA Basketball games globally. When Amazon began airing Thursday Night Football
games last fall, Nielsen reported a total viewership figure of 13 million for its first exclusive game, which included U.S. Prime Video subscribers who streamed
on Twitch.
</item 132>

<item 133>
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
</item 133>

<item 134>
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
</item 134>

<item 135>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
The thing we’re jacked into and collectively creating seems more like a global endocrine system than anything we might have visualized in the years while
“cyber” was a prefix. This may seem a banal observation, given that Marshall McLuhan was talking about the global nervous system more than fifty years ago. We
had enthusiasm about cybernetics and global connectivity over the decades and, more recently, a revitalization of theory about networks and kinship and rhizomes
and all the rest. (The irony is that with fifty years of talk on “systems thinking,” we still have responses to things like COVID-19 or climate that are almost
antithetical to considering interconnected systems — dominated by one set of expertise and failing to incorporate the social sciences and humanities). So —
globally connected, yet divided into silos, camps, echo-chambers, and so on. Social media platforms are acting as agents, structuring our interactions and our
spaces for dialogue and solution-building.
</item 135>

<item 136>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
I’ve donated hours and hours of my life to this deceptively simple roguelike bullet-hell — min-maxing various buffs in order to avoid waves of mob attacks. But
multiplayer changes everything. Having more reinforcements to fight waves of attacks means each player can try out unique combinations of weapons and buffs.
Just make sure you and your teammates stay in the same screen; there isn’t split screen.

Though packing up and moving is a pain in the neck in real life, Moving Out 2 turns the experience into a goofy, whimsical group experience. Play as a member of
the F.A.R.T. moving crew (yes, you read that correctly) attempting to move furniture, and other items, around some highly inconvenient spaces.

Now more than a decade old, Diablo 3 is still a great local multiplayer choice, especially on the Switch. The action RPG, which felt bombastic when it first
came out, has become a very comforting grind game that I get to share with friends.
</item 136>

<item 137>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
The channels publishers will pursue are varied, but Twitch streamers command a percentage of it. In recent years, we’ve seen a shift toward personality-based
promotion, with more and more publishers eschewing traditional press at launch in favor of coverage they can control. Blevins, by himself, apparently commanded
a $1 million payday for streaming Apex Legends, a game that’s popularity can be attributed to its enormous Twitch-focused launch.

Who can actually compete in the environment all of these conditions have created? Giant publishers who make live-service games, mostly. All 10 of the
most-watched games on Twitch in 2022 were live-service games with regular updates. And the cost goes beyond money. As Fortnite took off, developers at Epic
Games said that they experienced months of crunch that required 70-to-100-hour weeks to produce that industry-shaping content despite the publisher’s deep
pockets. That’s the model that a lot of this hinges on, an egregious work week that often still requires the cheap benefits of outsourcing and contractors who
are routinely laid off.
</item 137>

<item 138>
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
</item 138>

<item 139>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The game is utterly devoted to giving the players the feeling of playing a hero in the Marvel universe with tons of cool powers and power categories based on
key Marvel heroes like Spider-Man and the Hulk. The system is easy, streamlined, and really carries the four-color comic book flavor. Probably one of the
coolest aspects of the game is that while there is an exhaustive list of Marvel heroes and villains at the back of the book, you can create your own hero with
their own power set and use that “bestiary” of heroic and villainous figures as allies and enemies in your own heroic adventures. For those of us who’ve always
wanted to make their own X-Gene Mutant, Spirit of Vengeance, or Spidersona, this is a must-have book that will bring hours of enjoyment.

Masks of the Masks

Superhero comics, for all their many flaws, remain my life’s great passion.
</item 139>

<item 140>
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
</item 140>

<item 141>
Sarah Michelle Gellar hits out at Roblox after her son’s account gets hacked (The Independent - Life and Style, 2023-12-06T16:45:51+00:00)
According to TechCrunch, its millions of users range between ages eight and 18, although its key demographic is between nine and 15 years old.

(Instagram / Sarah Michelle Gellar)

Many social media users on X, formerly known as Twitter, were surprised by Gellar’s unexpected feud with the online gaming platform.

“This is the most important beef of 2023,” one person said, in response to Gellar’s Instagram Story post.

“Buffy vs Roblox is where all this Millennial vs Gen Z discourse has been heading,” another user joked.

While one user agreed that “being hacked on Roblox is life ruining,” someone else wondered why Gellar’s 11-year-old son was using his mother’s credit card in
the first place. “Oh please. That’s not that bad,” they said. “And I don’t know why parents let their children use their debit/credit cards on games, like, make
them pay themselves!”
</item 141>

<item 142>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I’ve rolled for every character, grinded out all of said characters, 100%-ed the exploration, completed every quest — did all the stuff that would burn anyone
out. Honkai: Star Rail is Hoyoverse’s answer to the Genshin Impact burnout.

The slower-paced turn-based combat, the ability to auto-battle (if your teams are strong enough), and the smaller maps make it the perfect daily game for me to
funnel my interest into without feeling exhausted. The characters are fun, flashy, and easy to latch onto. Should I main the sneaky but elegant Kafka, who uses
damage-over-time skills to whittle her opponents away? Or should I use the brooding Blade, who unleashes huge attacks at the cost of his HP? Ah, I guess I’ll
let my wallet decide — it is a gacha game, after all. —JL

20.
</item 142>

<item 143>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
I do believe someday someone will build a dating app on Roblox. It’ll be very safe. It’ll be for 17-and-up people, and it’ll be an interesting way for people to
connect.

Talk to me about this advertising push you guys are also making and how it connects to the changing demographics of the user base. Are they related? And how big
do you see the ads business becoming?

I think it’s really interesting. The amount of engagement is north of 5 billion hours per month on the platform, and more and more of that is north of
17-year-old engagement. And when we think about what advertising is, a lot of it is fandom. It’s seeing a poster of something I like, maybe historically seeing
something in a newspaper. More recently seeing something as a web banner, and then more recently seeing something as a very native natural video segment or
something like that. But we do believe there’s something beyond that, which is the 3D experience.
</item 143>

<item 144>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The whimsically illustrated rulebook lays out the tools by which you’ll lay bricks for your city, weaving together your ideas and your fellow players’ to
establish Landmarks, Residents, and Neighborhoods, all on a quest to find the city’s true names. It’s a beautifully simple game, guided by a Compass, which can
be anything — literally. It’s almost impossible for me to capture the magic of this game with words, because each session we played was so entirely unique, from
the verdant turtle-city in the sky we built out in stages to the haunted shell of a city we later used as our D&D setting. It’s a perfect game full stop, but
especially for those seeking to rekindle their creativity, or simply to sit down and create with friends.

Triangle Agency

“I laughed so hard my face hurt.”
</item 144>

<item 145>
With Amo, the founder of Zenly wants to make social apps social again (TechCrunch, 2023-11-19T12:07:20+00:00)
With Amo, the founder of Zenly wants to make social apps social again The startup raised $20 million and is launching ID today

In 2018, I wrote a TechCrunch article stating that 2018 was “the year social networks were no longer social.” Reflecting on that article, I’m not sure that 2018
was the turning point. But the premise of the article still holds up well.

At some point, social networks were no longer about connecting with your closest friends, keeping up with long-distance family members and feeling a special
connection with people you love.

TikTok, Instagram, Snapchat, Facebook, YouTube and X (formerly Twitter) are all slowly evolving to become the same infinite scrollable feed of
algorithm-optimized short videos from top performers.

And it turns out that I’m not the only one who has noticed that social networks have been slowly drifting away from their original purpose.
</item 145>

<item 146>
Cell phone shocker as 97% of kids use their device during school hours and beyond, says study (FOX News - Health, 2023-10-01T09:05:26+00:00)
Licensed clinical social worker Jennifer Kelman in Boca Raton, Florida — who provides expert advice on the Justanswer platform and was not involved in the study
— shared some of the negative repercussions of kids spending large amounts of time on their phones.

"They lose the ability to have face-to-face interactions, and to converse and connect with others," she said in an interview with Fox News Digital.

"The phones and all the apps aren’t real-life interactions, and there is beauty in connecting with others face-to-face that is lost," Kelman went on.

Kids also lose out on developing problem-solving skills, since they aren't typically tasked with negotiating "tough spaces" or navigating human challenges, the
expert added.

BACK TO SCHOOL: TIPS FOR HOMESCHOOLING THE KIDS AS MORE PARENTS DITCH CLASSROOMS

"The more apps we use, the more likely it is that we lose parts of ourselves, our confidence and self-esteem," said Kelman.
</item 146>

<item 147>
2023 in social media: the case for the fediverse (The Verge, 2023-12-19T13:00:00+00:00)
There’s this picture from more than a decade ago that still goes viral on the web every once in a while. You’ve probably seen it: it was created by the venture
capitalist Andrew Parker, and it compares a few dozen startups with subsections of Craigslist. Back then, Craigslist was all things to all people online, and a
generation of startups figured they could do part of the job a lot better.

Some of those companies failed — sometimes because of Craigslist! — but some also became gigantically successful. Airbnb worked because it was more searchable,
reliable, and trustworthy than a random Craigslist listing; StubHub sold you secondhand tickets without the 50 percent chance those tickets were fake; Etsy
offered a much more fun shopping and discovery experience than a bunch of text listings and crappy photos.

For a decade, startups tried to unbundle Craigslist. Now they can do the same for social networks.
</item 147>

<item 148>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
And I think our vision of what we’re working on goes really almost to the future of communication. It goes to the evolution of the mail system, to the telegraph
system, to the phone system, to, as we saw in covid, the video system. We just think inevitably there’s a generation beyond that, which is immersive 3D
communication, whether it’s playing together, whether it’s trying to graduate from high school together during the midst of covid, whether it’s a simulation of
our Roblox office inside Roblox. We go and have a simulation of our office, and we come together for serendipitous events, whether it’s going to a concert. So
our belief is, this type of technology is bigger than gaming. Gaming is a part of it, side-by-side concerts and working together, so I think we’ve evolved to a
utility vision of this type of platform.

I think you made a prediction at RDC a couple of weeks ago about dating.
</item 148>

<item 149>
Rogue Trader’s role-playing embraces the brutality and freedom of Warhammer 40K (Polygon, 2023-12-06T13:00:00+00:00)
I love the characters, the environments, the writing, the lore, and the flow of battles. But I have concerns with the game’s pacing. By the end of the first
chapter, I had leveled up 16 times. Each level offered marginal rewards, like being able to move slightly farther during the character’s turn in combat or
having a higher parry chance when being attacked. A slow drip-feed system means each level feels less important, and even though I’m growing stronger, I don’t
get that sense of long-term satisfaction.

It’s especially frustrating to hit a roadblock like the one at the end of Act 1, where an incredibly tough boss rolls out of nowhere and spanks my crew — and I
can’t leave to go grind experience somewhere else. I eventually found out a way to cheese the fight by focusing on my melee fighters’ positioning, but it took
far too long banging my head against the wall. The victory tasted like ash in my mouth after all that frustration.
</item 149>

<item 150>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Like all great RPG supplements, The Monster Overhaul not only offers answers for these questions and more, it also teaches the reader how to continue answering
them long after these published tables and suggestions are exhausted. A monstrous achievement that should be on every GM’s shelf.

Bonus: Reach of the Roach God

Reach of the Roach God is the hardcover high-watermark of A Thousand Thousand Islands (ATTI), a series of zines, that presents a system-agnostic setting
inspired by the folklore of Southeast Asia. Odoyoq, the roach god, senses new ways it can insinuate itself into the lives of non-roachkind. The three schemes
are presented as both traditional adventures and as collections of facts — about the setting, about the people living there and their motivations, about the
desires of the god and the machinations of its agents. Events will quickly throw a small village, a monastery, and a necropolis into chaos. Two gazetteers and a
sourcebook on the roaches follow, giving the GM ample material to expand the campaign.
</item 150>

<item 151>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
But that would also be underselling the game, and understating things quite a lot.

Diving into the mysterious Blue Hole, Dave spends the first two quarters of his day swimming deeper into the colorful abyss, discovering both sea life and a
story that’s equally absurd and earnest. When you’re not picking up sea urchins or spearfishing sharks, Dave is assisting the rest of Dave the Diver’s cast of
characters — his sushi business partners, a community of seafolk, an anime-obsessed weapons expert, and a pair of dolphins. At night, Dave slings sushi and
pours drinks at the restaurant, frantically running back and forth between clearing dishes, delivering sushi, and refilling the freshly ground wasabi. Between
all that, Dave’s harvesting rice and vegetables on a farm, curating a hatchery, racing seahorses with mermaids, and taking down a suspicious group masquerading
as environmental activists. Somehow, there’s even a well-done rhythm video game — starring one of those anime idols that the arms dealer loves — that makes
perfect sense.
</item 151>

<item 152>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
It won’t always be right, though. But it becomes the epicenter of where the conversation is. And then I’ll think what percentage of our population really wants
to earnestly take the breath and say, let me stop doomscrolling, and let me just wait until people can do the work, synthesize it and then help me react?” he
continued.

“We are also so plugged into all these storylines, whether it’s from traditional media, whether it’s from user-generated — someone on their phone, you know,
posting to a Telegram group. We are overwhelmed and overloaded, and it’s unfortunately appealing to the worst parts of a lot of our instincts,” Ohanian added.

In part, some of the issues around how social media platforms developed had to do with how the companies were originally developed. Ohanian, for example, shared
that Reddit grew out of his running of a forum site in college, when he believed that online community felt as real as offline.
</item 152>

<item 153>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
In the last few years I’ve witnessed friends and family dashing to help parents with poorly designed online banking systems, unruly fridge alarms, “upgraded”
software that has changed beyond recognition, apps and phones that don’t function as expected, and numerous other technical challenges.

Frankly, technology is often baffling to me, too. Luckily I have kids who delight in parenting me – advising, explaining and guiding me on all things digital.
But studies suggest that this helpfulness might not be as beneficial as we think. Grappling with new and baffling things forces the ageing brain to work in
novel ways. A recent study from the University of Texas involving more than 200 elderly adults found that those who engaged with technology had better cognition
and memory than their non-engaging peers.

Digital engagement – whatever the device – protects the brain

Even the stress we experience while battling with our computer can be helpful, sharpening our mental acuity. The study authors concluded that digital engagement
– whatever the device – protects the brain.
</item 153>

<item 154>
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
</item 154>

<item 155>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
But as for social media as a whole, of which Reddit would presumably play a part, Ohanian said it brings out the “worst parts of our nature in many ways.”
What’s more, he expressed worries about the desire for people to be first and win on whatever leaderboard a platform features, which then leads to a situation
where misinformation is able to spread.

Humans evolved trusting the faces & voices we knew around the campfire. The idea of believing something bc of experts/institutions you've never met is actually
new to our species. I visited @UVADemocracy + chatted with @karaswisher + @dkroy about what's next for social media. pic.twitter.com/PMBXi7T3vv — Alexis Ohanian
🇦🇲 (@alexisohanian) October 31, 2023

“Now, there’s so much pressure to be first, and UGC — user-generated content — will always win. It won’t always be right, though.
</item 155>

<item 156>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Suddenly, “live service” was everywhere — and games like Overwatch, which couldn’t achieve a similar pace, were posed as disappointments by content creators.

Does an average player truly need their favorite game to give them something new, week in and week out? Developers say getting half of their players to actually
finish games is unusual and worth celebrating, because the reality is that most people will never finish a game they start. Twenty-two percent of purchased
games on Steam are unplayed outright. A number of things affect these percentages, like being a part of a sale or Game Pass, but the statistics still paint a
picture. A reported 25% of players between the ages of 18 and 34 enjoy games between three and six hours a week, 28% play two hours or less, and 19% play
between 13 to 24 hours or more, according to Statista. As they get older, fans apparently spend less time in games. In the most engaged age group, half of all
players only log a couple of hours or so per week in their favorite games.
</item 156>

<item 157>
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
</item 157>

<item 158>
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
</item 158>

<item 159>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
This investment alone means any time you buy a game built on Epic’s Unreal Engine, Tencent (and Sony) is getting a cut. Tencent is the biggest investor in
games, with thousands of tendrils across the industry — if you played something this year, Tencent was probably involved.

On a smaller scale, companies like Netflix and Devolver Digital have also dabbled in acquisitions recently. Devolver started buying studios in 2020, and it now
owns Croteam, Dodge Roll, Doinksoft, Firefly Studios, Nerial and System Era Softworks. Annapurna Interactive bought South African studio 24 Bit Games in
November. Netflix launched its Games division in 2021, and it’s already purchased four studios, including Oxenfree developer Night School and Alphabear company
Spry Fox.

Night School co-founder Sean Krankel told Engadget in June that the move to Netflix was a boon for the studio, providing financial security, a dedicated working
space and plenty of marketing support for its projects.
</item 159>

<item 160>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
There was plenty of opportunity to mingle within the walls of the convention center, which even had a designated room to decompress and make friendship
bracelets, but organic interactions seemed constrained to Twitch-sponsored events. The diverse programming and various meetups could only do so much in an area
with so few casual social spaces.

Lowco, Moni and multiple other Twitch users commenting on Moni’s UserVoice post all questioned why TwitchCon couldn’t take place in San Diego again. Some have
floated hosting both a West Coast and East Coast TwitchCon, if capacity is a concern. VidCon, which has traditionally been held in Anaheim, California, recently
launched a second convention earlier this year in Baltimore, Maryland.

“Ultimately, TwitchCon is a community celebration,” Lowco said. “We are there to meet up with our viewers and fellow streamers. Let’s pick places that make it
easy for us to gather.”
</item 160>

<item 161>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Our campaign is called The Heartsguard Saga, and it’s based off Deven Rue’s map of a place called Euphoros. My players are at around level 15 and I frequently
give them a variety of amazing and unique gear that I’ve dreamed up all on my own... which they go on to forget they have, and never use. We used to play in
person, but since the pandemic I run the game virtually online from my house. I put a camera hovering over my gaming mat, and make a labeled grid for the
players so they call out, “Move me from A5 to B10.” During important rolls, I even make my players face their camera toward their dice for added suspense!

Petrana Radulovic, entertainment reporter

I’d wanted to play Dungeons & Dragons since I was in high school, but I never knew how to get into it.
</item 161>

<item 162>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The book itself has a stunning and distinct art style that immediately transports you into the doom metal fantasy of the setting; but that’s only a small part
of its allure.

Unlike many TTRPGs that one merely has aspirations of playing one day, Mörk Borg does everything in its power to make the game easy to run. Although it’s a
short read, no line is wasted. Even item descriptions are dripping with hints at nefarious deeds one must have done to acquire them. The optional classes are an
absolute delight for those of us that savor the idea of playing the unsavory. From the esoteric introverts that choose to make their hovel far from prying eyes
to the unfortunate discarded-at-birth cutthroats who’ve had to scratch out a living any way they can, there is something for everyone. There is always the
option of creating something more tailor-made if none of the classes are appealing, but I appreciate that Mörk Borg offers beginner-friendly ideas and
archetypes to help you create something that fits right into the gritty setting.
</item 162>

<item 163>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Neither is recycling press releases as posts. To keep up with the evolving culture, candidates are expected to be content creators as much as they are
politicians, regardless of the social media platform they’re using. Authenticity is currency online, even if it’s manufactured by a team of strategists.
Candidates don’t need to have the innate knack for posting for successful campaigns, Riedl said, as long as they hire someone who does.

Gen Z voters are particularly resistant to flagrant pandering, and quick to shut down any forced pop culture reference as cringe. Cringe exists across party
lines — Hillary Clinton’s “Pokémon Go to the polls” still haunts the internet — but candidates don’t need to rely on youth culture to build followings.

Memeing throughout his campaign worked for Fetterman, Henry said, because that dry humor aligns with his background as “a guy from rugged Pennsylvania” who
“doesn’t try to act cool.”
</item 163>

<item 164>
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
</item 164>

<item 165>
2023 in social media: the case for the fediverse (The Verge, 2023-12-19T13:00:00+00:00)
Decentralized social media is often compared to email, in that you don’t have to compose, organize, and read your messages all in the same app, and you and I
don’t have to use the same tools to communicate. Email apps can have different interfaces, different privacy policies, even wildly different ideas about what
email is for. Every app knows what an email address is, and every email address can talk to every other.

The point is that email is just data, and lots of apps can understand and manipulate it. When Meta’s Adam Mosseri posts on Threads and you see it on Mastodon,
that’s the fediverse at work. If you post on Mastodon and I see it in my Pixelfed feed, that’s fediverse too. When I comment on your Flipboard post and it shows
up as a reply in the Mastodon feed you check through the Mammoth app? Pure fediverse, baby.
</item 165>

<item 166>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
6 insurrection—an event unseen for centuries in American politics. Then there’s the first major European ground war since World War II in Ukraine, not to
mention market crashes in 2008 and 2020 that recall the Great Depression itself. As the first digitally native generation, Gen Z is experiencing it all through
videos, images, and articles online, which is shaping their mental health, workplace attitudes, and financial habits in visible ways.

It’s no wonder, this Gen Z reporter notes, that 46% of young workers ages 18 to 26 say that they are regularly so distraught over what is happening in the news
that they are unable to function at work, according to a 2023 Edelman report. By comparison, 38% of millennials, 24% of Gen Xers, and 19% of baby boomers and
older generations say the same.

Everything about their behavior communicates that Gen Z is just not okay with it.
</item 166>

<item 167>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
“I feel like the majority of my life has been in front of a screen,” Turner “Tfue” Tenney reflected amid tears. A fateful kill against Tyler “Ninja” Blevins
back in 2019 had catapulted Tenney to fame, and his audience went on to outgrow that of Twitch’s most mainstream star. Yet in 2022, Fortnite’s golden boy —
whose name is synonymous with the battle royale game’s most recognizable character, Jonesy — called it quits. For many, Tenney’s retirement video was a sign of
yet another Twitch star grappling with burnout: sad, yet familiar. In essence, though, Tenney walking away from it all cemented the end of an era for the games
industry.

Polygon is celebrating TwitchCon 2023 with a package of stories covering streaming trends and news from the show. Check it out!

Tenney was the real deal, a perfect nexus of undeniable charisma and tenacious talent on display at least eight hours a day for years.
</item 167>

<item 168>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Many would say the writing is on the wall for Twitch, after endless headlines about losing top talent, poor management, bad platform policies, and creator
burnout. But the idea that Twitch has lost its way after an ostensible golden era is an easy narrative that misses something much starker. If Twitch is in
trouble in 2023, it’s not because things have gotten worse. Everything you’re seeing is the natural progression of an unsustainable system. The prognosis has
always been terminal; we’ve just refused to see it because it’s been profitable.

It didn’t take long for publishers to see that Twitch could make or break a game. Around 2018, Twitch and its personalities turned Fortnite into a juggernaut so
powerful, much of the gaming industry started molding itself in its image. While an approachable aesthetic and surprising gameplay made for good viewing, what
kept Fortnite from being a mere fad was the model. Before, content expansions and adjustments could take months, if not years, to hit, and you might have to
shell out money to see any of it.
</item 168>

<item 169>
Cell phone shocker as 97% of kids use their device during school hours and beyond, says study (FOX News - Health, 2023-10-01T09:05:26+00:00)
Of the 85 participants under age 13, 68% used social media and had at least one app rated "teen" or higher – allowing access to "age-inappropriate experiences,"
the study suggested.

TikTok was the most popular app used by kids aged 11 and 12, while nearly half (45%) of participants used apps with mature or adult-only ratings, such as porn
sites, fantasy sports and betting apps, according to the study findings.

UNDERAGE DRINKING DANGERS: THESE ARE THE STATES WITH THE HIGHEST RATES OF TEEN ALCOHOL USE, STUDY FINDS

More than two-thirds of all participants admitted they sometimes or often find managing their use of technology difficult — or that they use it to escape
"sorrow" or "negative feelings."

They also said they've missed sleep due to being on their phones at night.

"People feel good and are enhanced by interactions with others … Those feelings cannot be replicated by connecting through a phone."
</item 169>

<item 170>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
Lowco, the streamer who proposed to her girlfriend onstage during TwitchCon’s opening ceremony, praised Twitch for improving its communication and transparency,
and told TechCrunch that Clancy engaged with streamers all weekend. To run Twitch, she said, “you really need to understand the culture.”

“There’s a reigniting feeling that we as creators are being heard and can be a part of Twitch’s decision making process,” Lowco told TechCrunch. “Dan Clancy’s
presence this year made a tremendous impact on the atmosphere. He was everywhere, taking pictures, listening to creators, IRL streaming and truly being part of
the TwitchCon experience.”

But it wouldn’t be TwitchCon without some grumbling. Though attendees said Twitch itself had improved, many expressed frustration about the event’s location.
The convention took place on the Las Vegas Strip, an area that’s expensive, not walkable and lacks spaces to casually hang out with other streamers.
</item 170>

<item 171>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Translation? SEO is now baked into everything. Bastilla, for example, specializes in email campaigns, which he called “deliverability.”

As a person who militantly unsubscribes to any and all marketing emails, I suddenly felt claustrophobic, surrounded by people who annoy the rest of us for a
living. Why does it always seem to surprise me, even after all these years, that the way we behave on the internet is often quite different from how we act in
real life?

I wandered off to wait in line for a drink, where I noticed several people nonchalantly making space in a corner, as if to move out of the way for a bartender
carrying empty glasses. There, squirming along the ground, was the alligator himself, wagging his tail, snout held shut by a thin strip of electrical tape. His
handler was nowhere in sight. It was an unsettling vision, a predator pretending to be just another party guest.

“They should untape the mouth!” someone shouted. “I’m not even scared.”
</item 171>

<item 172>
One year later, ChatGPT is still alive and kicking (TechCrunch, 2023-11-30T14:10:43+00:00)
A Pew Research survey from August showed that only 18% of Americans have ever tried ChatGPT, and that most who’ve tried it use the chatbot for entertainment
purposes or answering one-off questions. Teens might not be using ChatGPT all that often, either (despite what some alarmist headlines imply), with one poll
finding that only two in five teenagers have used the tech in the last six months.

ChatGPT’s limitations might be to blame.

While undeniably capable, ChatGPT is far from perfect, owing to the way it was developed and “taught.” Trained to predict the likeliest next word — or likeliest
next parts of words — by observing billions of examples of text from around the web, ChatGPT sometimes “hallucinates,” or writes answers that sound plausible
but aren’t factually correct. (ChatGPT’s hallucinating tendencies got its answers banned from the Q&A site Stack Overflow and from at least one academic
conference — and accused of defamation.)
</item 172>

<item 173>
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
</item 173>

<item 174>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Her “Among Us” stream, which featured creators like Pokimane, Hasan Piker, Corpse Husband, Mxmtoon and other Twitch celebrities, was one of the most viewed
streams in the site’s history. Ocasio-Cortez has hosted multiple wildly successful streams since, from charity fundraising streams to discussing labor issues
with viewers.

Rep. Matt Gaetz (R-FL) famously struggled with his own Twitch debut. Last year, he launched his channel with a 30-minute diatribe about the January. 6 Capitol
riot, featuring former Trump speechwriter Darren Beattie. The stream peaked at just six live viewers. He left his chat room open when he finally went offline,
which allowed Twitch users to bombard his channel with ASCII dicks. Between walls of lewd — but incredibly creative — text art, users bashed Gaetz and
encouraged other viewers to read about the allegations of sex trafficking against him. (The Justice Department ultimately concluded its investigation without
charging Gaetz.)
</item 174>

<item 175>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
wasn’t consigned to the newcomers, though. Larian Studios, fresh off two years of early-access development and riding the reputation it had garnered from
Divinity: Original Sin 2, saw fit to release a role-playing game in which you can kill off nearly every main character the moment you meet them. Remedy
Entertainment — let’s be honest, this group has always been strange — made a sequel that’s equal parts horrifying, hilarious, fun, and fabulous. And Nintendo?
Well, Nintendo had another banner year. That’s no surprise. The real surprise? It finally let go, and let players toy with the digital molecules of its most
revered series. More on this below.

As the year comes to a close, it’s intoxicating to see developers of all sizes, in every genre, with every tier of budget, mining the depths of interactive
design, branching this way and that as they follow their respective veins of gold. They’re nowhere near the bottom of that particular expanse, of course — and
that’s a heartening thought.
</item 175>

<item 176>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 176>

<item 177>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
Even worse, the system is addictive, with notifications delivering hits of dopamine in a part of what historian and addiction expert David Courtwright calls
“limbic capitalism.” Society has more or less sleepwalked into this outrage-industrial complex without having a real analytic framework for understanding it.
The tech platforms and some research groups or think tanks offer up “misinformation” or “disinformation” as the framework, which present the problem as if the
problem is bad content poisoning the well, rather than the structure itself being rotten. As Evgeny Morozov has quipped, “Post-truth is to digital capitalism
what pollution is to fossil capitalism — a by-product of operations.”
</item 177>

<item 178>
2023 in social media: the case for the fediverse (The Verge, 2023-12-19T13:00:00+00:00)
Right now, every social platform is a universe unto itself. The only way to see your Facebook posts is to sign up for Facebook’s rules, Facebook’s aesthetic,
Facebook’s features, Facebook’s moderation, Facebook’s algorithm, and Facebook’s business model. That’s not just a bad user experience, it’s a ridiculous way to
run a company. Facebook has to invent and maintain all these things, just as every one of its competitors does. It’s an impossible task but just as impossible
to compete with; you can’t build social products without building an entire social graph from scratch, and good luck with that.

In a fediverse world, rather than try to build another all-encompassing Facebook from scratch, an enterprising developer can pick one or a few of its features
and try to do better. Users can pick their favorite app — or two, or two hundred — through which to get their posts.
</item 178>

<item 179>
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
</item 179>

<item 180>
‘Zoom fatigue’ is common struggle for remote workers. Here’s how to handle it, according to experts (FOX News - Health, 2023-12-01T11:25:35+00:00)
CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

"Whenever you’re able, suggest audio-only meetings that don’t require screens so people can do things they would naturally do in an in-person setting, like move
around or look out a window," she advised.

"Walking away from our screens can reduce the urge to multitask, reduce eye fatigue and increase our capacity to move around."

Turning off the self-view option can also be helpful, Corcoran said — "it can be particularly distracting and draining because we’re not used to seeing our own
images so much."

As the use of video platforms is still relatively new for many professionals, Corcoran noted that the long-term effects aren’t yet known.

CLICK HERE TO GET THE FOX NEWS APP

"That being said, we know that constant feelings of fatigue, exhaustion and physical strain or tension do correlate with negative mental health outcomes," she
said.

"It’s important to take steps to reduce Zoom fatigue before it leads to things like chronic stress or burnout."
</item 180>

<item 181>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Ken Russell, a Democrat who left the Miami City Commission to run for a House seat in 2022, leaned into the cringe with bait-and-switch thirst traps reminding
viewers to vote. In another video titled “Appealing to the youth vote,” he recreated Steve Buscemi’s “How do you do, fellow kids?” to encourage voter
registration.

Audience engagement doesn’t rely on forcing fun. North Carolina Rep. Jeff Jackson updates constituents on TikTok, breaking down topics like the government
shutdown in concise explanatory videos without the frills of internet humor. Even though his content is less exciting, his account has over 2.2 million
followers.

As an alternative to the politician-influencer, some campaigns are focusing on mobilizing creators who already have an engaged audience. Biden is not on TikTok,
but his digital strategy team is building an “army of influencers” to reach viewers who wouldn’t typically keep up with the White House press corps.
</item 181>

<item 182>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
In its heyday, Fortnite was about as ubiquitous and popular as a game can be. Streaming gameplay routinely drew hundreds of thousands of viewers on Twitch,
where a cottage industry of pro Fortnite players emerged, all laser-focused on Epic’s polished battle royale. Epic keeps its metrics under wraps, but back in
2020 the game had more registered players than the population of the United States.

Epic’s hit game has both imported and exported popular culture since its launch in 2017. Like other live service online games, Fortnite releases new content
every three-ish months, refreshing the destinations scattered across its cartoony island locale, changing the rules of physics and generally adding additional
mayhem, often in the form of weapons.

Those seasons are punctuated by flashy concerts and pop culture tie-ins, like a psychedelic Ariana Grande show, an in-game lightsaber fight with Darth Vader or
the appearance of Dragon Ball Z’s Goku as an in-game skin.
</item 182>

<item 183>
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
</item 183>

<item 184>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
(The Justice Department ultimately concluded its investigation without charging Gaetz.)

Looks like Matt Gaetz foray into streaming on Twitch is working out pic.twitter.com/S4GEDbgu8v — The Serfs (@theserfstv) September 30, 2022

Platform culture matters

To engage with users online, politicians must understand the culture of the platform. The streamers who appeared on Ocasio-Cortez’s stream brought their own
fans, who may not have been politically engaged at all before their favorite creator introduced it to them. As a regular gamer herself, the representative is
also up to date on the most popular games on Twitch; in 2020, it was “Among Us,” but in her most recent stream, she played the cooperative puzzle game “Pico
Park.” Gaetz, on the other hand, fumbled his launch by treating his stream like a podcast recording, limiting the back-and-forth banter with viewers that makes
Twitch so engaging.
</item 184>

<item 185>
TwitchCon 2023 was better than last year, but everyone hated Las Vegas (TechCrunch, 2023-10-26T00:15:43+00:00)
Las Vegas’ frenetic pacing is enthralling for many, but some Twitch users complained that the city’s energy didn’t fit the Twitch demographic. Moni’s UserVoice
post noted that the sensory overload that makes Las Vegas feel like Las Vegas isn’t as alluring for introverted gamers.

“I want to be mindful of the target audience Twitch serves — I would probably assume many of us felt the same about the overstimulation,” Twitch streamer
herokerrey commented. “While I understand in-person events are a hype/stimulating experience, pairing it with one of the most active cities in the world may not
have been the best pick.”

Other users commented that they missed the spontaneous get-togethers that made previous conventions so enjoyable, and that the offsite events like creator
mixers were scattered across the city. One commenter complained that transportation between events took as long as actually attending the events.
</item 185>

<item 186>
Hitting the Books: We are the frogs in the boiling pot, it's time we started governing like it. (Engadget, 2023-10-01T14:30:34+00:00)
A number of works outline the contours and dynamics of the current media ecology and what it does — Siva Vaidhyanathan’s Antisocial Media, Safiya U. Noble’s
Algorithms of Oppression, Geert Lovink’s Sad by Design, Shoshana Zuboff’s Surveillance Capitalism, Richard Seymour’s The Twittering Machine, Tim Hwang’s
Subprime Attention Crisis, Tressie McMillan Cottom’s writing on how to understand the social relations of Internet technologies through racial capitalism, and
many more. At the same time, there’s reasonable counter-discussion about how many of our problems can really be laid at the feet of social media. The research
on the impacts of social media on political dysfunction, mental health, and society writ large does not paint a neat portrait.
</item 186>

<item 187>
Why Mozilla is betting on a decentralized social networking future (TechCrunch, 2023-11-03T17:43:00+00:00)
And I think also then access to content that spurs those conversations and seeds those conversations. And it all being kind of a delightful user experience —
but we’re at the early days of that,” she adds.

Another avenue of thought is to create spaces within the fediverse where consumers can have civil and direct conversations within smaller communities, instead
of shouting into the void, so to speak. As to what that will look like, is less clear. Will it be different instances or just new ways of forming communities,
by building out features or experiences? O’Hara couldn’t say, only noting that experimentation will be needed.

Importantly, trust and safety will also be key to Mozilla’s instance. Its content policies indicate strict measures around hate speech, impersonation,
self-harm, harassment, misinformation, violent and sexualized content, and more, in addition to illegal content, like CSAM (child sexual abuse material) and
promotion of illegal goods.

But there’s a chance that playing it too safe can make a product less compelling as a Twitter/X alternative.
</item 187>

<item 188>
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
</item 188>

<item 189>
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
</item 189>

<item 190>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
The massive online shop for skins and other character customizations betrays Epic’s loftier aspirations of building an interconnected virtual online world — a
kind of metaverse, if you will.

In Fortnite, the map is everything. A bad map can ruin a chapter and players often wax nostalgic about in-game locales — usually alliterative hotspots with
names like Tilted Towers or Loot Lake. Without a clear glimpse into what Fortnite’s player base looks like these days, it’s tough to know why Epic would decide
to go retro and bring the game back to an older save state.

In 2023, Fortnite is far from dead. The game is still very popular, even if it’s not clear exactly how popular. But if Fortnite was once lightning in a bottle,
between other free-to-play rivals like Apex Legends, Call of Duty: Warzone and others, that bottle is a lot more crowded these days.
</item 190>

<item 191>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
In this game, players embody wildsailors: swashbuckling adventurers who traverse a strange and vibrant world made of fantastical vegetation. The character
generation process encourages delightfully bizarre concepts like pinwolf-taming sharpshooters trapped in amber, omen-speaking moth chefs, or even collections of
a thousand spiders wearing skin suits. The mechanics are structured around a d6 dice pool system with bands of success that generate interesting outcomes no
matter what you roll.

The beautifully illustrated rulebook not only allowed me to add my own twists, but actively endorsed it, with multiple sections dedicated to alternate ways of
running encounters and ideas for creating your own unique lore. My players and I had an absolute BLAST playing The Wildsea both on and off stream, and we were
stoked (but not surprised!) when it won an Ennie this year. If you’re looking for a narratively focused game with an imaginative world and mechanics that
inspire cinematic play, then give The Wildsea a shot!
</item 191>

<item 192>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
As the owner of the Xbox ecosystem, Microsoft was already a massive player in video games, but purchasing a tentpole AAA studio solidified its position in the
top three. Activision and Blizzard are the owners of Call of Duty, Diablo, Overwatch, World of Warcraft and Starcraft, but the real meat of this deal comes from
King, the mobile division. King operates Candy Crush Saga, a game with 238 million monthly active users, which is more than twice as many as Activision
Blizzard’s combined player bases. Candy Crush Saga has generated more than $20 billion in lifetime revenue, and King routinely outperforms Activision and
Blizzard in terms of quarterly returns. Mobile gaming remains a huge business, especially in the Chinese market, which represents the largest and most lucrative
audience in video games.

Though the $69 billion Activision deal was the biggest in Microsoft’s history — that would be its $26 purchase of LinkedIn in 2016 — it wasn’t the company’s
first video game acquisition.
</item 192>

<item 193>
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
</item 193>

<item 194>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
This is a story, broken into pieces, we learn. One that ended badly before. One that will likely end badly again. Will you still put it together?

Alan Wake 2 is full of words but few are in order. It is set in places of confused geography, full of people who don’t quite belong, in rooms that might be
different each time you enter them. Alan Wake 2 is wrong, and you must make it right, if you can.

Remedy Entertainment’s assured masterpiece is less about stories and more about dreams — the way they can slip from frightening to absurd at a moment’s notice,
about how we can get lost in them, learning from our experiences or succumbing to insecurities. How video games can mimic their shape, or lack thereof.

It is about repetition, and the way we find meaning in stories and people and places by returning to them over and over, wondering if we changed or they did.
</item 194>

<item 195>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
In early 2022, Valve released my favorite video game console. But even I had some gripes. With the Steam Deck, I could — for the first time — play the bulk of
my sprawling collection of video games wherever I’d like. But I tended to bundle it with a huge portable power supply. I also couldn’t quite shirk how much
better games looked on our family’s OLED TV.

And yet, for me, an adult with limited time to play video games alone in a quiet room, nothing could beat the Steam Deck’s freedom. Barring the occasional
diversion, Valve’s handheld PC had served as my preferred gaming option ever since I published our review. Then, last week, the Steam Deck OLED arrived. It’s as
if the Steam Deck team collected a laundry list of complaints about the original, then responded to all of them one by one.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences.
</item 195>

<item 196>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
“The amount of media and content that we consume, political and cultural, where people get their information … It’s getting more and more intertwined,” Henry
said. “To be effective ideologically, when it comes to campaigns and these wins that we want, we have to understand how these ecosystems work, and be
strategically using them or else we risk being left behind.”

Engaging with voters online requires more than just working with popular creators. In Ramaswamy’s case, an endorsement from Jake Paul only drove animosity from
TikTok viewers. While his older brother, Logan Paul, has made the occasional social commentary on his podcast, the younger Paul has rarely engaged with politics
or social issues. Jake Paul is generally disliked online for the running list of allegations against him, including sexual assault accusations.

The Paul brothers have a reputation of promoting anyone and anything for a paycheck, and when Jake Paul posted a political endorsement out of the blue, viewers
immediately questioned how much Ramaswamy paid him.
</item 196>

<item 197>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Through the early aughts, The Epoch Times grew from an online effort to a weekly physical newspaper, with a home base in New York and a TV production company,
New Tang Dynasty Television. It raised money from followers and was staffed by unpaid volunteers. It ran aggregated articles on international issues from Voice
of America next to Thanksgiving Day explainers, dispatches from Falun Gong parades, and exposés on atrocities alleged to have been committed by the Chinese
Communist Party.

By 2019, it had gone mostly digital and was spending millions of dollars on creating a network of Facebook pages and groups and running aggressive pro-Trump ad
campaigns. The move toward explicit support of Republicans, despite Li’s teachings to stay away from U.S. politics, was foreshadowed by Li’s comments at a Falun
Gong conference a year before.

Li said that Falun Gong’s media ought to put a “constructive” spin on the news, to advance the group’s aims.
</item 197>

<item 198>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
We’ve always used the term “human co-experience” or “bringing people together.” The metaverse context, as we know, was coined with the book Snow Crash a long
time ago. And it’s interesting. It’s gone and ebbed through various flows. But I guess we imagine this more as a communication and connection platform. We’ve
never really used the term metaverse a lot, and I think going forward, we’ll probably always think of ourselves as a communication and connection platform.

Alex Kruglov: Hi, my name is Alex Kruglov. I run a startup called pop.in, which is also in the social gaming space but for a much older user base. I’m curious:
when you think about 24 hours in a day and you talk about the future that you see with a billion daily actives and all kinds of time spent not just playing
games but anything from dating to shopping and so on, what are people not going to be doing and switching?
</item 198>

<item 199>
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
</item 199>

<item 200>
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
</item 200>
=== END ITEM id=77b94eb65f1e57da ===
