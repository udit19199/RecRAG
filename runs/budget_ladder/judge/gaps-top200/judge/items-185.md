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

=== ITEM id=b81d581a7ef73775 ===
Gold sentences and facts:
Sentence 0: And so, alongside the big improvements, Valve has made a gaggle of minor physical upgrades with its new iteration.
  Fact 0.0: Valve has made a gaggle of minor physical upgrades with its new iteration.
  Fact 0.1: Valve has made big improvements with its new iteration.
  Fact 0.2: The minor physical upgrades are part of the new iteration alongside the big improvements.
Sentence 1: We look at Valve and we see a store that could be both, but they’ve decided to focus exclusively on games.
  Fact 1.0: Valve looks at a store that could be both.
  Fact 1.1: Valve decided to focus exclusively on games.
Sentence 2: The Steam Deck OLED will go on sale on November 16th at 1pm ET, and Valve has units ready to ship that same day.
  Fact 2.0: The Steam Deck OLED will go on sale on November 16th at 1pm ET.
  Fact 2.1: Valve has units ready to ship on November 16th.

Retrieved items:
<item 1>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Stunningly fast response times of 9.2 milliseconds and support for every current-generation console feature, by way of its four HDMI sockets, justified crowning
the C3 as the Best TV for Gamers.

We call this our best TV for gamers for a reason: It has a lightning-fast response time of 9.2 milliseconds, and it has four HDMI 2.1 ports to connect your PC,
Xbox, Playstation, and Switch. Outside of gaming, it works fantastically well as a TV, with perfect black levels, and a great center mount that helps you place
it on existing TV stands.

Extra large OLED TVs typically come with extra large price tags. This LG model is one of the rare deals that lets you have both top-tier image quality and a
massive display at a reasonable cost. Perfect black levels and gorgeous HDR make this one of the best TVs for larger rooms, especially if you like darker movies
and shows.

Photograph: Walmart

We've always liked Samsung's Frame models because they hide in plain sight.
</item 1>

<item 2>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
This is a fantastic opportunity to supplement your library with some of the biggest releases of 2023, like Diablo 4 and Starfield, but you can also find
discounts on essential titles that you may have missed, like Valiant Hearts, Her Story, or Celeste. Below, we’ve highlighted some of the winners from the 2023
Game Awards, but we also featured a larger list of winners from previous years.

Cocoon is the latest title from a studio founded by Jeppe Carlsen, the person responsible for the unsettling narrative platformers Limbo and Inside. This
psychedelic odyssey is a personal favorite amongst much of the Polygon staff and won Best Indie Game during the 2023 Game Awards.

The hyper-stylized, rhythm-based action game Hi-Fi Rush was nominated for a number of categories in the 2023 Game Awards and ultimately took home the prize for
audio design, and with good reason.
</item 2>

<item 3>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Just try not to make those salmon so happy you end up with bruised forearms (you’ll see what I mean).

is selling for just $8.63 ($4 off) at Amazon. The kid-friendly party card game by the Exploding Kittens creators is something you can play to completion in just
a few minutes. It’s a great ice breaker for adults and children alike, getting everyone out of their seats and quickly causing a raucous. Just try not to make
those salmon so happy you end up with bruised forearms (you’ll see what I mean). Resource management game Splendor is on sale at Amazon for $19.97 ($25 off),
which is one of its lowest prices. It’s a competitive game set in Renaissance Europe, where you compete with up to three other players to build the best jewelry
business — and it’s a modern tabletop classic.

Verge Deals / Sign up for Verge Deals to get deals on products we've tested sent to your inbox daily.
</item 3>

<item 4>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
We think it's probably due for an update soon though.

Photograph: Amazon

If you like to take digital notes, the Kindle Scribe (8/10, WIRED Recommends) is the first of Amazon's e-readers that lets you write on the enormous 10.2-inch
screen like a regular notebook. However, if you want to write in the margins of books, you'll have to settle for using sticky notes. That's frustrating given
the point of spending this kind of money is to write on it (marking up books is better on the Kobo Elipsa).

Photograph: Amazon

The Fire Max 11 (5/10, WIRED Review) is Amazon's biggest, nicest, and most overpriced Fire tablet. This deal makes it much more palatable. The display and new
fingerprint sensor are nice, as is the ability to use the keyboard without resorting to Bluetooth, but the Fire OS operating system leaves much to be desired
(like a decent app store).
</item 4>

<item 5>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
On Monday, Fortnite publisher Epic Games will drag a tech giant into court, alleging that its mobile app store is an illegal monopoly. You may be feeling some
déjà vu!

After all, didn’t Epic already go to trial with Apple, resulting in a ruling where Apple (mostly) won? Didn’t Epic fail to #FreeFortnite with its Llamacorn
legal gambit? Didn’t that all happen years ago? What are we doing here again?

The short answer: while Epic’s antitrust claims against Apple got their day in court, a similar lawsuit against Google never did. On November 6th, Epic v.
Google will finally go to trial... a mere 1,180 days after Epic originally sued.

Hi, I’m Sean, and I’ll be your guide to this whole delightful mess.

Update, December 15th, 2023: It’s basically over now. What happened? Read this, this, and this to get the whole picture.

Original story continues:

Llamacorn what now? What is happening?
</item 5>

<item 6>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
So there are absolutely no hard feelings, and we’re grateful that they joined the case because they did help in critical ways. Epic will continue to fight for
all developers, seeking remedies, and... I don’t know if Sundar is going to be calling me, but if he does, all of our discussions will be directed toward
solving the problem for everyone.

A lot has changed since you filed the original lawsuit over three years ago. For a bit there, it seemed like Epic had an interest in expanding outside of games
with acquisitions like Houseparty and Bandcamp. What changed? And did app store restrictions play into that at all?

Let’s see. No... well, not directly, anyway. We have a really broad strategy of building games and technology. We’ve had huge success in recent years with the
Unreal Engine gaining adoption among all kinds of industries even beyond games. We’ve also run into our own financial limitations. You know, we expanded the
company to nine times the size we were before Fortnite took off.
</item 6>

<item 7>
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
</item 7>

<item 8>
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
</item 8>

<item 9>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
And I’m slightly disappointed the adorable penguins from the movie didn’t make an appearance somewhere in Wonder’s ice levels.

Have you ever seen a Boo this big? Screenshot by Sam Rutherford/Engadget

But on the whole, Super Mario Bros. Wonder is a marvelous game. Its art and animations have a level of polish that’s practically unmatched by rival titles, and
the addition of Wonder Seeds subverts your expectations and keeps this 40-year franchise feeling new and innovative. In a lot of ways, Wonder reminds me of my
favorite 2D Mario game: Super Mario World. While I wish it didn’t take more than 10 years for Nintendo to create a proper sequel to its last mainline
platformer, if that’s what it takes to get a game like this, I’m happy to sit and wonder what’s next for Mario.
</item 9>

<item 10>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
Other companies with unions established in the past two years include Avalanche Studios, Anemone Hug, CD Projekt RED, Experis Game Solutions, Keywords Studios,
Sega of America, Tender Claws and Workinman Interactive.
</item 10>

<item 11>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$59 at Amazon

Storage for consoles and PCs

A massive 1TB SanDisk Extreme microSD card is now $89.99 $79.99 ($13 off) at Amazon. That can store a whole lot of games on a Steam Deck or Nintendo Switch.

Samsung Evo Select microSD card (512GB) $ 30 $ 40 25 % off $ 30 $ 30 $ 40 25 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $30 at Amazon

Western Digital WD_Black SN850X SSD $ 70 $ 180 61 % off $ 70 $ 70 $ 180 61 % off The WD_Black SN850X is one of the fastest M.2 drives around, with a sequential
read speed of up to 7,300 MB/s and a write speed of up to 6,600 MB/s.
</item 11>

<item 12>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Email (required) Sign up By submitting your email, you agree to our Terms and Privacy Notice . This site is protected by reCAPTCHA and the Google Privacy Policy
and Terms of Service apply.
</item 12>

<item 13>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
But that would also be underselling the game, and understating things quite a lot.

Diving into the mysterious Blue Hole, Dave spends the first two quarters of his day swimming deeper into the colorful abyss, discovering both sea life and a
story that’s equally absurd and earnest. When you’re not picking up sea urchins or spearfishing sharks, Dave is assisting the rest of Dave the Diver’s cast of
characters — his sushi business partners, a community of seafolk, an anime-obsessed weapons expert, and a pair of dolphins. At night, Dave slings sushi and
pours drinks at the restaurant, frantically running back and forth between clearing dishes, delivering sushi, and refilling the freshly ground wasabi. Between
all that, Dave’s harvesting rice and vegetables on a farm, curating a hatchery, racing seahorses with mermaids, and taking down a suspicious group masquerading
as environmental activists. Somehow, there’s even a well-done rhythm video game — starring one of those anime idols that the arms dealer loves — that makes
perfect sense.
</item 13>

<item 14>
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
</item 14>

<item 15>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
The HDR OLED model is what they would have released the first time around, if the technology had existed before 2022. The handheld market has evolved quickly —
in just over a year, the Steam Deck proved there’s widespread demand for handheld PCs, and its success helped drive chip makers and display manufacturers to
build hardware specifically for high-fidelity mobile play. This is great news for Valve and the Steam Deck, and also the other handhelds coming out of companies
like Ayaneo, ASUS, Ayn, Logitech, Retroid and Razer. Hell, maybe even Playdate will get an HDR OLED display one day. (Just kidding; Playdate is literally
perfect).

So, no, the HDR OLED refresh isn't the Steam Deck 2, but it is a welcome improvement on an already good device. The Steam Deck OLED is the facetuned,
photoshopped, spit-shined version of Valve’s handheld, and it features tangible, clever improvements.
</item 15>

<item 16>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Galaxy-spanning faction quests give you plenty to do, but it’s the side quests that really make you feel like the captain in something Star Trek adjacent:
generation ships and superhero hideouts and colonies of clones. There’s good sci-fi here for those willing to make the journey.

It’s true that the game oversold the idea of a galaxy with over 1,000 planets, a number that pales in comparison to the game’s most obvious competitor, No Man’s
Sky. It’s a shame this became so much of the focus thanks to Bethesda’s marketing, because that same focus obscured the absolutely fascinating new game plus
mode at the game’s heart. Consider this: No Man’s Sky is the game that realizes the universe’s infinite number of planets, while Starfield realizes the
universe’s infinite number of possibilities. —Clayton Ashley

33.
</item 16>

<item 17>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
Epic Games will specifically reference one agreement it had made with the OEM OnePlus, to make Epic games available on its devices through the Epic Games app.
But OnePlus had to cancel the deal over concerns that the arrangement would have it bypassing the Google Play Store. The case will also examine a deal between
Google and Samsung that Epic says was designed to prevent the Galaxy Store from being a competitive threat and require Google Play Billing on apps distributed
by Samsung.

Epic will argue Google’s developer agreements are anti-competitive

A second set of agreements Epic will highlight are those between Google and Android app developers themselves. One such program, the “Project Hug” initiative, a
part of the Google Games Velocity Program, will be cited as an example of where Google paid competitors not to distribute their apps on Android outside of the
Play Store by targeting those that were most at risk of attrition from Play, then approaching them with a monetary offer.
</item 17>

<item 18>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Meanwhile Sophie, who was named Ubisoft's content creator of the year, told the BBC she "just wants the games to win".

"We want everyone to be able to play video games that they want to play, we want them to be accessible for everyone," she said.

"Obviously, we're going to have our opinions, but if the end result is good games, that's fine with us."

This Instagram post cannot be displayed in your browser. Please enable Javascript or try a different browser. View original content on Instagram The BBC is not
responsible for the content of external sites. Skip instagram post by cadaea Allow Instagram content? This article contains content provided by Instagram. We
ask for your permission before anything is loaded, as they may be using cookies and other technologies. You may want to read Meta’s Instagram cookie policy,
external and privacy policy, external before accepting. To view this content choose ‘accept and continue’. Accept and continue The BBC is not responsible for
the content of external sites.
</item 18>

<item 19>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The panel has a wider color gamut (110% DCI-P3, for the visual obsessives) and the beautiful, inky blacks that OLED dorks like myself adore.

Steam Deck OLED’s bigger, better battery Valve’s promise of 30-50% more battery raised one obvious question: Is that comparing the OLED model with a Steam Deck
running its original firmware (which had poor battery life), or a Steam Deck using the latest firmware? Valve’s answer: the latter! So if you’re a Steam Deck
owner, expect those big battery improvements over your current Steam Deck experience.

The OLED panel also has a 90 Hz refresh rate — perfect for frame doubling from 45 frames per second. In case that jargon means nothing to you, suffice it to say
that gameplay on the Steam Deck OLED looks smoother.
</item 19>

<item 20>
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
</item 20>

<item 21>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
You know, we expanded the company to nine times the size we were before Fortnite took off. And so we’re just trying to forge the strategy where we’re living
within our means and doing everything we absolutely can.

But we’ve gotten so much traction with Fortnite in so many different ways, and with the Epic Games Store, right, we’re going to continue investing heavily here.
The Epic Games Store is the untold success story in the background. Since it launched in 2018, we now have 80 million monthly active users. Steam has 120
million, so we’re catching them fast! Fortnite has more concurrent users right now than all Steam games combined. You should really expect dramatic changes that
benefit all developers over the next few years.

[Editor’s note: Sweeney isn’t right about Fortnite having more concurrent users than Steam. Epic spokesperson Natalie Muñoz confirmed Sweeney misinterpreted a
Polygon story about how Fortnite hit 7.6 million players at a time when the entirety of Steam had 10.1 million.
</item 21>

<item 22>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
Other days, when my to-do list felt as long as a CVS receipt, I morphed into a double tap fiend, so much so that I sometimes felt like a flamenco dancer
snapping away with their castanets.

Double tap activates the primary action of an app. GIF by Amelia Holowaty Krales / The Verge

I got a rundown of how double tap works when I reviewed the Series 9 and Ultra 2, but it hits differently once you start using it in your day-to-day life.
Controlling gadgets with gestures is often gimmicky — tech that seeks to show off rather than solve a problem. But double tap does solve a genuine problem and
is born from accessible design that serves real needs. That, in turn, made me more curious about what went into creating the gesture, the tech behind it, its
limitations, and what it implies for the future of smartwatches.

The chip behind double tap

Double tap technically isn’t a new gesture so much.
</item 22>

<item 23>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
Well… both sides lost! But Epic arguably lost more. Even though Apple has incredible power over the iPhone, Judge Yvonne Gonzalez Rogers ruled the company
didn’t have an unfair monopoly in this case – partly because she decided the relevant market for Fortnite was “digital mobile gaming transactions” rather than,
say, iPhone apps. She also decided that Epic violated its developer agreement with Apple and would have to pay.

But she also barred Apple from keeping iPhone users in the dark about alternate ways they can pay for apps – and may have even allowed developers to add their
own payment mechanisms. I won’t dwell on the Apple ruling, as I’m ethically bound, but my colleague Adi Robertson has a comprehensive breakdown.

How can Epic possibly have a case against Google when Apple already won?

Epic declined to answer this on the record, among other questions we asked... but three things to consider:

1) That was a different case. Also, that one’s not over till the Supreme Court weighs in or declines to take a look.
</item 23>

<item 24>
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
</item 24>

<item 25>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
To my surprise, it feels less gimmicky than I expected. But despite Apple’s efforts, it doesn’t take long to run into double tap’s limitations.

Double tap makes using the Smart Stack more intuitive, but I wish it could scroll AND select. GIF by Amelia Holowaty Krales / The Verge

Media controls are a good example. Should a double tap either pause or play your music? Or should it let you skip to the next track? If you’re someone who uses
your smartwatch to control playback on smart speakers, the former makes more sense. If you’re a runner and the wrong song pops up on your playlist, the latter
is more useful. I’ve run into this in various scenarios, but this happens to be one of only two instances where you can choose what double tap does. (For me,
I’ve set double tap to skip to the next track.)

That lack of choice is also apparent in third-party apps.
</item 25>

<item 26>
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
</item 26>

<item 27>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
Valve will be selling three models:

$649 - 1 TB OLED (up from 512 GB)

$529 - 512 GB OLED (up from 256 GB)

$399 - 256 GB non-OLED Steam Deck (up from 64 GB)

Plus, for a limited time, the company will offer a special edition 1 TB Steam Deck OLED made with a translucent shell for $679 — only in the U.S. and Canada.
Though let’s be real: This thing will sell like hotcakes and Valve will reconsider the definition of “limited supply.” Have I considered ordering one of these
limited editions? Yes. But I am also practicing restraint. Like, how many Steam Decks should one human have?

I suppose that’s the question, really. If you already have a Steam Deck, is the OLED model technically an incremental improvement? Yes. But you might find that
the screen and the battery justify the double dip.
</item 27>

<item 28>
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
</item 28>

<item 29>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Players take on the role of soldiers and other hangers-on just trying to make it out alive. The heady mix of dice-driven gunplay and a playing-card-style
encounter creation makes it easy to run. But the fun begins even before that with character generation, which uses old school randomized tables to simulate an
entire military career. If you’re looking to get your video gaming buddies around the table for something that doesn’t require a headset or shouting down
pre-teens in a glitchy public lobby, the all-inclusive starter set comes highly recommended.

Project ECCO

It’s a near-impossible task to get a consistent group together, so solo TTRPGs have become my primary method of gaming. However, the barrier for me is finding a
game with a balance of narrative and mechanics that isn’t overwhelmingly crunchy, but also isn’t open-ended to the point of choice paralysis. For me, Project
ECCO found that balance.
</item 29>

<item 30>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
For me, Project ECCO found that balance.

A story of time travel and cosmic horror, Project ECCO is easy to get into and relatively quick to play (three to 10 hours per game). Between the hundreds of
narrative prompts, unlocking various time travel “devices” (coins, dice, tarot cards, etc.), and the absolutely stunning layout, this is one of my favorite
TTRPGs, period.

Played in the pages of a yearly planner, Project ECCO hits every beat of a good time-travel story: time loops and timeline divergences, a shady and controlling
Time Travel Agency, and an unknowable cosmic Entity consuming spacetime. As you play, you (literally) burn through the days of your planner, creating an
artifact, marked and changed by the telling of your agent’s story.

For an example of gameplay and a masterfully produced actual play, listen to the Project ECCO miniseason of My First Dungeon with game designer Elliot Davis.
</item 30>

<item 31>
Teenage Engineering's K.O. II sampler proves the company can do cost-friendly cool (Engadget, 2023-12-19T15:00:38+00:00)
I used extra caution, along with some needle-nosed tweezers to support the fader as I applied its cap and so far… so good?

Photo by James Trew / Engadget

The K.O. II name tells us that Teenage Engineering considers this something of a sequel to the original PO-33 K.O. Clearly the K.O. II isn’t a Pocket Operator,
but its retro desk calculator aesthetic does take subtle design cues from that series. At 12-inches diagonally, it’s in iPad territory size-wise. The K.O. II
also runs on AAA batteries (or USB power) which is another nod to the PO series. It’s hard to say how long it’ll run on those batteries and it’ll vary from
brand to brand, but I’ve been using some cheap rechargeables for over a week and they seem to be going strong.

Personally, I was never particularly enamored with the Pocket Operators and much prefer the form factor of the K.O. II.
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
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
In early 2022, Valve released my favorite video game console. But even I had some gripes. With the Steam Deck, I could — for the first time — play the bulk of
my sprawling collection of video games wherever I’d like. But I tended to bundle it with a huge portable power supply. I also couldn’t quite shirk how much
better games looked on our family’s OLED TV.

And yet, for me, an adult with limited time to play video games alone in a quiet room, nothing could beat the Steam Deck’s freedom. Barring the occasional
diversion, Valve’s handheld PC had served as my preferred gaming option ever since I published our review. Then, last week, the Steam Deck OLED arrived. It’s as
if the Steam Deck team collected a laundry list of complaints about the original, then responded to all of them one by one.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences.
</item 33>

<item 34>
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
</item 34>

<item 35>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
And critically, Microsoft has a habit of making its big blockbuster games available to play on Game Pass, for a monthly fee, on the first day they release.

Image source, EPA-EFE Image caption, Bethesda, which is owned by Microsoft, launched its new game Starfield in 2023 - but only on Xbox and PC

It's up to gamers to decide for themselves whether it's a better deal to buy the game or pay to access it.

But it is worth noting this concerned the UK regulator so much it made sure Activision Blizzard games couldn't be streamed exclusively on Xbox for 15 years.

That might be because Microsoft has form here - when the hotly anticipated Starfield came out in September 2023 to critical acclaim, it was available
exclusively on PC and Xbox, and playable on Game Pass from day one.

If games are still on PlayStation, what's in it for Microsoft?

Even with games still able to appear on PlayStation, it's Microsoft who will be winning out.
</item 35>

<item 36>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Engadget

Hades is my most-played game on the original Steam Deck, so I used that to test out Valve’s battery life claims. Though it doesn’t support HDR, a game like
Hades pops on the OLED, and its animations look more fluid than on the LCD version. The OLED lasted four hours and 23 minutes before dying. With the same
settings (800p with a 60 fps cap and similar brightness) the original model died after two hours and 42 minutes. That’s a 62 percent improvement, surpassing
Valve’s own estimates, though batteries degrade and I’ve had my LCD Steam Deck since the device’s launch in early 2022. In a stress test that involved playing
Elden Ring with everything maxed out, the OLED battery lasted two hours and 20 minutes, about 40 percent longer than the original.

Playing the Steam Decks back-to-back highlighted another significant quality-of-life improvement: heat management.
</item 36>

<item 37>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$245 at Amazon$250 at Best Buy

Seagate Storage Expansion Card (1TB) $ 130 $ 220 41 % off $ 130 $ 130 $ 220 41 % off Proprietary SSD expansion for the Xbox Series X / S consoles. The
plug-and-play drives are designed to be as fast as the Xbox internal SSD and are sold in 512GB, 1TB, and 2TB configurations. $130 at Best Buy

The best TV and streaming device deals

2022 Samsung The Frame TV (55-inch) $ 1000 $ 1500 33 % off $ 1000 $ 1000 $ 1500 33 % off Samsung’s art-inspired 4K TV features a QLED display and an anti-glare
matte display, which provides artwork and photos with qualities that resemble an actual canvas.
</item 37>

<item 38>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
It's our top pick in our best microSD card guide because it was the most consistent of the ones we tested, with some of the best overall speeds and all of the
important ratings that a good card should have: U3, V30 and A2. It'll be a great pick for your tablet, smartphone or Nintendo Switch, and it comes with a
full-sized adapter in case you need to use it with a camera or connect it to your computer.

Backbone One

The Backbone One is a well-built gamepad that snaps around the sides of your phone and works immediately with just about any game that supports controller
input. It’s also convenient for cloud streaming games from a console or PC. Right now both its USB-C and Lightning models are down to $70, which is $30 off.
That’s not an all-time low, but discounts on the device are relatively uncommon. We gave the One a positive review last year, and we currently highlight it in
our guide to the best handheld gaming systems.
</item 38>

<item 39>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
I think the philosophy change would do both of those companies much good.

If you get your way in terms of being able to freely put your own store on Android, do you believe that would only be a game store or would it also be an app
store? We look at Valve and we see a store that could be both, but they’ve decided to focus exclusively on games.

So the Epic Games Store isn’t a games store, right? It’s the store operated by Epic Games. So we have a lot of non-games there already. We have the Brave web
browser, we have a number of software creation tools including Unreal Engine, and there’s more coming, including some other awesome creation tools and
productivity tools. We’ll host any app anybody wants of any sort.

I think the gaming market is something we’re uniquely close to, and so I think we would likely be able to forge closer partnerships and opportunities in gaming,
but we’ll be open to everybody on Android as we are on PC.
</item 39>

<item 40>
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
</item 40>

<item 41>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
It sports drift-free Hall effect sticks and is compatible with PC, Nintendo Switch, and Android.

8BitDo Ultimate Bluetooth Controller $ 56 $ 70 20 % off $ 56 $ 56 $ 70 20 % off The 8BitDo Ultimate Bluetooth Controller comes with its own charging dock,
features remappable controls, and is compatible with the Nintendo Switch, Steam Deck, and Windows PCs thanks to its Bluetooth and 2.4GHz connectivity. Unlike
the 2.4GHz-only version, it features drift-free Hall effect sticks. $56 at Amazon (black)

The RGB-ified PowerA Spectra Infinity Enhanced Wired Controller for Xbox and PC is on sale at Amazon for $29.99 ($15 off). In addition to its colorful lights,
it’s one of the cheapest controllers around to sport hair trigger lockouts.

for Xbox and PC is on sale at Amazon for $29.99 ($15 off). In addition to its colorful lights, it’s one of the cheapest controllers around to sport hair trigger
lockouts.
</item 41>

<item 42>
Discogs’ vibrant vinyl community is shattering (The Verge, 2023-10-07T14:00:00+00:00)
According to the sellers who spoke with The Verge, bugs abound: the European seller, for example, had just been dealing with an issue with the platform’s refund
button. “Discogs said it was PayPal’s fault, and PayPal said it was Discogs’ fault,” he says. “It caused stress for the buyers, and so I had to do direct
refunds — which meant I was refunding not just what I made but Discogs’ and PayPal’s commissions as well, effectively losing money on the refund.” Melkisethian,
speaking a month later, had just noticed a shift in the way shipments are processed that required manually entering information in steps that used to be
automated.

Besides the baseline functionality of the site, there are other improvements that could bring Discogs closer in line with its competitors. “There are other
seller tools and seller initiatives that we’ve been asking for for years that have never been done — like any kind of tie-in with Google, any kind of
integration with social media, the kinds of things basically other platform has,” says Martin.
</item 42>

<item 43>
The best portable chargers for your gear (Polygon, 2023-11-17T13:10:12+00:00)
You can get this two-pack of 100 W-ready, six-foot-long, USB-C-to-C cables at Amazon for $15.99.

Related The best Nintendo Switch accessories

Best power bank for your Steam Deck

Each Steam Deck console includes a 45 W USB-C wall adapter, so it’s a good idea to find a power bank that can meet that power level when you’re on the go.
Thankfully, some options exist that can do this. One thing to note during your search is that only batteries that support the PD 3.0 spec, including the two
options below, can recharge the Steam Deck at its fastest speed.

Related The best Steam Deck accessories

Best portable charger for your laptop

The number of laptops that can recharge via USB-C is growing, making it possible to use the same charger to refill your laptop as you do your phone or Nintendo
Switch. For instance, Apple’s entire MacBook lineup allows it, as do several popular Windows laptops, like the Dell XPS 13, Razer’s Blade gaming laptop, and
more.
</item 43>

<item 44>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
The best deals of the year were once known to occur during Black Friday and Cyber Monday, which in 2023 take place on Friday, Nov. 24, and Monday, Nov. 27,
respectively. Not anymore!

In 2023, the best Black Friday deals kicked off on Nov. 17 at Amazon, Best Buy, Walmart, and other retailers. Instead of hosting all of the doorbuster deals on
one day right after Thanksgiving, retailers see the value in maximizing the amount of time you have to shop for products before Black Friday. And I’ve gotta
say, it’s quite nice to not feel rushed while shopping.

In addition to presenting you with the best board game deals and price drops on gaming monitors, plus deals on SSDs and microSD cards, there are some bits of
info and wisdom I’ve organized into sections below that might help you feel more informed as you begin to shop for the holidays.
</item 44>

<item 45>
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
</item 45>

<item 46>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
And so even as Microsoft was crushing corporate competitors, the developer experience was excellent. [Editor’s note: Netscape might feel differently.]

“Even as Microsoft was crushing corporate competitors, the developer experience was excellent.”

Google and Apple both treat developers as adversaries — they try to attack our revenue streams and prevent us from competing with their products. They’ve built
these massive self-preferencing schemes all around excluding developers and disadvantaging third-party developers. I think this is very shortsighted. I think
any tech company — Apple, Google included — would be much better off in the long term if they viewed developers as awesome partners and did everything they
could to support them and empower them and not get in their way financially.

And this has been our philosophy with Unreal Engine, for example, and the Epic Games Store. We just want to be a cool partner that helps other companies succeed
the way we do. And I think philosophy change... perhaps it will only come with a generational change in the company’s management.
</item 46>

<item 47>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
One is to rely on Steam, which supports the DualSense controller with its SteamInput API. That makes Sony’s controller a first-class citizen in the eyes of
Steam, right next to the Xbox controller, and plenty of games should offer no-fuss DualSense support.

If you have PC games that you want to play on other services, like PC Game Pass, Epic Games Store, and more, you might experience some middling compatibility
with the DualSense. However, adding them as a “non-Steam game” within Steam can solve for this. To do this, click the “Add a Game” option in the bottom left
corner of the Steam client, then find the executable file (.exe) in your storage.
</item 47>

<item 48>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
The focus of the M3 chips is enhanced graphical capabilities. Compared to the previous M1 chip, Apple asserts that the M3 renders at 2.5 times the speed and has
a CPU that is 30% faster. The event’s videos looked great (of course they did — they were produced by Apple), but one delightful quirk was that they were all
shot on iPhones, showing off that the phones are becoming more and more capable, even for professional work.

Magic Leap, an augmented reality hardware company, has replaced its CEO Peggy Johnson with Ross Rosenberg, marking the completion of its enterprise pivot.
Johnson joined Magic Leap in August 2020 and led the shift in business strategy. Her successor previously served as executive at Belden and First Solar, and
will now guide the company through its next period, as the company faces the daunting challenge of achieving profitability.

More from hardware land:

Is it a bird? Is it a plane?: Shield AI, a startup specializing in autonomous flying systems for the U.S.
</item 48>

<item 49>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
Since they’re meant for both experienced gamers and children who might be new to the franchise, they often locked more challenging levels behind the story’s
completion. This meant the beginning of the game could be a slog as you rushed through easier levels to get to the more challenging bits. But with the addition
of difficulty ratings and hidden paths that lead to 5-star levels long before you finish the game, there isn’t the same rush to get to the “good stuff.” And I
should say that 4- and particularly 5-star levels are balanced just right. Completing one feels like a rewarding challenge, without crossing over into
punishing.

I do have some very minor complaints about things like mummy enemies (pulling their wraps feels a bit tedious) and I fear the Elephant Suit might be a bit
overpowered in comparison to the Drill Hat. The 5-star levels and rhythm stages are also so good I wish there were more of them, I just can’t get enough.
</item 49>

<item 50>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Not Sonos fast there: Audio company Sonos scored a big $32.5 million win against Google a while back. Now it transpires that the company’s patents were deemed
unenforceable and invalid. Whoops. A federal judge threw out the $32.5 million win this week.

When it clicks, it really clicks: We took a deep look at Pixel 8, and our team discovered that it delivers solid performance and design upgrades. The camera got
a particularly enthusiastic shout-out, with Darrell declaring that Google’s Pixel 8 Pro camera is the new mobile photography champ, and Brian waxing lyrical
about the phone’s picture-snapper in “The camera’s still the thing.”

Who needs computers anyway?: It seems like all our mobile devices may be starting to cannibalize sales of personal computers — Ron reports that PC shipments
decline slows in Q3 2023 and that Apple’s sales plunge over 23%.

Let’s get together

Reddit’s API-powered chaos continues, but it appears that things are starting to resolve a little.
</item 50>

<item 51>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
“I like the PS5 DualSense because it’s incredibly precise — using it, after coming from previous gen controllers, felt like putting on glasses and seeing the
world come into focus” —Nicole Clark

To get around using Steam entirely, you can download an app called DS4Windows along with some drivers, which ensures game compatibility on PC by emulating the
DualSense as an Xbox controller. The app gives you a host of settings to customize the DualSense’s button mapping, if you wish. And, in case you want to go down
the rabbit hole of figuring out which PC games support the DualSense’s haptics and adaptive trigger features (and the steps to getting them to work), the site
PCGamingWiki has you covered.

Related Here are the best PS5 accessories

The DualSense is the official controller for the PS5. In games that support its features, it can have realistic-feeling haptic feedback and gyroscopic motion
controls, and its triggers can provide tension to make certain actions feel more realistic. There’s no better controller for the PS5 than this one.
</item 51>

<item 52>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
We’re coming up for air from our coverage of The Game Awards to loop our readers in on some of the best deals happening this weekend. If you’re looking to
experience some of the winners from the 2023 Game Awards for yourself, you can find discounts on a variety of titles on Steam. Some other highlights you might
want to check out include a sitewide sale on Blu-Rays from The Criterion Collection, and the Xbox Series X matching its Black Friday price on Walmart and
Amazon.

As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the
best-selling products that have made a recent appearance on our site.

The best gaming deals this week

Steam is discounting many contenders from the 2023 Game Awards and winners from the past nine years.
</item 52>

<item 53>
Teenage Engineering's K.O. II sampler proves the company can do cost-friendly cool (Engadget, 2023-12-19T15:00:38+00:00)
II. It’s still very portable, but feels a bit more “serious.” It’s also just very nice to look at, which is something Teenage Engineering is quite good at. The
model number, EP-133, indicates that we might see others in the line, so fingers crossed for giant calculator versions of other instruments, too.

In use

Fader fully checked and batteries in place, the K.O. II springs to life with a flourish of icons across its display. Those icons are actually fixed and not made
up of pixels. Teenage Engineering calls it a “Super segment hybrid display” which basically fuses the digital watch part with a bunch of colorful, cute custom
icons to let you know when certain modes or features are activated. It reminds me of the old Game & Watch handhelds where you can see where all the icons are
and they are simply switched on or off as needed.
</item 53>

<item 54>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The game improves upon Star Wars Jedi: Fallen Order in every conceivable way, with a more entertaining, action-oriented start and a ton of aerial movements and
lightsaber stances that make you feel even more like a seasoned Jedi Knight. Quality-of-life improvements like fast travel make the game less frustrating to
play, while the new locales packed with hidden collectibles and upgrades make exploration more rewarding.

But what makes Jedi: Survivor truly special isn’t this crude matter, but its luminous heart. You feel it in the memorable characters you meet on your galactic
journey, be it the people you help or the friendships you forge and reconcile with. It’s in the classic, crowded cantina where you actually want to go check in
with the barkeep. It’s in the tactile, reverent way you craft your lightsaber. And it’s in the kinetic set-pieces that remind you of the serials Star Wars was
originally inspired by. At its best, you really can feel the Force around you. —CA

31.
</item 54>

<item 55>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
In October 2019, Epic internally said it might pursue an aggressive pursuit model with the Epic Games Store, where it would aggressively pay more for exclusive
games and really pull in more and more users. Are you in the aggressive pursuit model?

No, we’re in a different model, which is called the “Ridiculously aggressive pursuit model.” If it’s a 10-slide deck, that’s on slide 11.

Did you get a bingo on your Verge bingo card?

Yeah, I think it was almost a complete shutout. I think there was only one cell in the entire board that was missing. I was really impressed — the thing for
that bingo card that really impressed me was “lick the cookie.” Do you remember? You may not even be old enough, but “lick the cookie” was in the 1999 US v.
Microsoft antitrust trial.
</item 55>

<item 56>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Hands on with the Pixel 8 Pro: Darrell took the newly unveiled Pixel 8 Pro for a whirl, and he liked what he saw. While very similar to last year’s model (the
Pixel 7 Pro), Darrell felt that the improved cameras, brighter screen and enhanced AI-powered features made it enough of an upgrade to (potentially) warrant a
purchase — minus the underutilized temperature sensor. Stay tuned for his full review.

Turmoil at Flexport: Dave Clark, the former Amazon executive who was ousted as CEO of Flexport just a year into the job, fired back at its founder and board,
calling recent reporting on the logistics company “deeply concerning.” Clark made the comments Monday in a lengthy post on social media site X following a
report from CNBC that provided new information about his last days at Flexport, a freight forwarding and customs brokerage startup valued at $8 billion.
</item 56>

<item 57>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Google Pixel Tablet

Photo by Cherlynn Low / Engadget Google Pixel Tablet $409 $499 Save $90 The 11-inch Pixel Tablet comes with a charging speaker dock that allows it to double as
a smart home hub. This deal marks a new all-time low. $409 at Amazon

The 128GB Google Pixel Tablet is down to $409, which is $90 off and a new low. The 256GB model is also on sale for $509. While we think Samsung’s Galaxy Tab S9
works better purely as a tablet, Google’s 11-inch slate still gets you a sharp LCD display, a speedy Tensor G2 chip and an easy-to-hold design that weighs just
over a pound. Its big hook, however, is that it can attach to an included charging speaker dock and double as a Nest Hub Max-style smart display. Android still
isn’t as optimized for large screens as iPadOS, but if that extra functionality sounds useful to you, the Pixel Tablet is worth a look.
</item 57>

<item 58>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
We know that because they came to us and told us they were doing that. And we know it because after all that went down, I talked to an Activision employee who
was close to that effort, working with the team building the store, and he reported that the entire store team Activision had employed to build their competing
store had been disbanded as soon as Activision signed their deal with Google.

[Editor’s note: We did not hear from such a person at trial; I’d be eager to speak to them now!]

We know Activision was telling Google they were building their computing store; we know in Google internal discussions they said they didn’t want Activision
building a competing store. They agreed to sign this deal, and they were gleeful about the fact they dissuaded perhaps their number one competitor at the time
from launching their own store.

Four years later, Microsoft acquired Activision Blizzard — and one of the big talking points from Microsoft to the European Union was that the merger
strengthened the company overall in order to provide a viable computing store on iOS and Android.
</item 58>

<item 59>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
“We believe people, especially teens, have the capacity to grow.”

Separately, Discord announced a slew of new features and enhancements slated to arrive either in the near future or down the line. To start, the platform’s
in-app shop, which Discord began testing last month with Nitro subscribers, will soon be available to all users. The marketplace features digital items people
can use to decorate their avatars and profiles. Discord will offer store discounts to Nitro members, as part of a new perk for signing up.

Discord

This week, the company will also start a broad roll-out of a feature called Remix. It allows users to edit an image directly within Discord’s mobile app and
share it with their friends and servers. The company spent much of the last year improving its Android and iOS clients. One recent update saw it improve app
launch times on both platforms.
</item 59>

<item 60>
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
</item 60>

<item 61>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
However, its biggest benefit is its Gulikit Hall effect analog sticks, which are resistant to developing drift over time by design. By comparison, the
potentiometer-based sticks used in the Ultimate 2.4g (and all of the other controllers mentioned so far) bear no such guarantee. There’s a possibility you may
never experience the issue firsthand, but the anti-drifting sticks alone might be a reason for some to consider buying the Ultimate Bluetooth.

The Ultimate Bluetooth is similar in a lot of ways to Nintendo’s Switch Pro controller, with its motion control support, rechargeable battery, and
Nintendo-style face button layout. However, it doesn’t have all of the same features. For instance, it doesn’t support NFC, so you can’t tap an amiibo on it,
and its haptics aren’t up to par with Nintendo’s. However, it’s one of a few third-party Switch controllers that can wake your console from sleep. If it’s
paired, press the home button, then shake the controller to awaken the Switch.

Update (Nov.
</item 61>

<item 62>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I also do not know how Recreate made me completely OK with picking up these cute animals and flinging them into black holes, poison clouds, or freezing tundras.
The second the match starts in Party Animals, all those cute fluffy corgis, rabbits, kitties, and ducks become my enemies. I will beat them with a bat until
they can’t wake up anymore, and I won’t think twice about it. Party Animals may have made me a monster? I don’t know.

The Gang Beasts-esque wiggly physics mixed with the cute characters makes for a perfect party game of fluffy fighting. —Julia Lee

Related September games you might have missed

45.
</item 62>

<item 63>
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
</item 63>

<item 64>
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
</item 64>

<item 65>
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
</item 65>

<item 66>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The triangle computer shader makes processing complex geometrical images more efficient. That, in turn, allows for higher-quality graphics and more scene
detail.

The results are impressive. I’ve been spending a bit of time with the Soulslike title, Lies of P. It’s basically Pinocchio with more swords. It’s of a small –
but increasing – number of day-and-date releases for macOS. A couple of years ago, it would have been inconceivable for the operating system to get the game the
same day as PS5, Xbox Series X/S and Windows. That said, the macOS gaming library still has a long way to go.

Indeed, the gameplay was smooth and detailed – something that also would have seemed impossible not all that long ago. Sony’s PS5 DualShock controller connects
seamlessly and makes for a fun portable gaming experience.

One thing I noticed during last week’s presentation is that Apple is leaning less heavily on Intel comparisons.
</item 66>

<item 67>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
Thou shalt not have a competing store on iOS and thou shalt not use a competing payment method. And I think Apple should be receiving at least as harsh
antitrust scrutiny as Google.

It’s interesting to me that because Google distributes the Android operating system as open source, they had to put all these deals out in the open. More out in
the open, I should say — certainly they still wanted to keep them secret.

But I’m going down my story about all the best emails from the Epic v. Apple trial — and we do have a lot of documents from both Apple and Google that show they
were similarly self-serving in terms of deals.

I’d say this is the thing that’s disappointed me the most with Apple and Google: even at the peak of the antitrust trial against Microsoft, Microsoft was
awesome to developers. Microsoft has always been awesome to developers, always being respectful, giving developers a great deal and treating them as partners,
you know? And so even as Microsoft was crushing corporate competitors, the developer experience was excellent.
</item 67>

<item 68>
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
</item 68>

<item 69>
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
</item 69>

<item 70>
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
</item 70>

<item 71>
The best portable chargers for your gear (Polygon, 2023-11-17T13:10:12+00:00)
If you buy something from a Polygon link, Vox Media may earn a commission. See our ethics statement .

Your time — and money — is precious. Polygon’s What to Buy has rounded up the best in gaming hardware, entertainment, tabletop, merch, and toys, and how to get
them for the best value, so you spend less time shopping and more time enjoying.

A power bank, also commonly referred to as a portable charger, is an essential purchase for anyone who’s on the go with a phone, tablet, or a gaming handheld
like a Nintendo Switch or a Steam Deck. It lets you recharge your precious gadgets one or more times via a USB connection, so you can keep talking, texting, or
gaming throughout the day.

Power banks range in price depending on a few factors: how compact it is, what kind of ports it has, how much battery capacity it contains (typically measured
in mAh), and how quickly it can recharge your devices.
</item 71>

<item 72>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
As the dangers around you grow, so too does your ship’s capabilities. And by adventuring into battles — metaphorical and otherwise — with the seas’ most
dastardly critters, you’ll always come out on the other side with some upgrades that allow you to catch even better fish and build an even bigger boat.

By the time you’ve spent 10 or so hours with Dredge, you’ll feel like a commercial fisherman who just happened upon something bigger and more foreboding than
they could have imagined — and that, perhaps, you’ve stared deep into some kind of black abyss, only to escape forever changed. —RG

Related Dredge invents and perfects the fishing horror genre

16. Final Fantasy 16

Developer: Square Enix

Where to play: PlayStation 5

Final Fantasy 16 kicks ass. The newest mainline entry in the long, winding series takes you on a lavish, unadulterated Game of Thrones-esque adventure.
</item 72>

<item 73>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The gameplay didn’t just help me stick with the game, but instead allowed my excitement to bubble over every time I took on a new mission. —Ana Diaz

15. Cyberpunk 2077: Phantom Liberty

Developer: CD Projekt Red

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Like the best DLC, Phantom Liberty does as much to expand on the base game as it does to reframe it. Alongside the sweeping Patch 2.0, which revamped Cyberpunk
2077’s role-playing progression systems, improved its enemy AI, and course-corrected a litany of other details, Phantom Liberty also adds a whole new district
to the dystopian world of Night City, complete with its own spy-thriller storyline.

The resulting Cyberpunk 2077 is not an entirely different beast than the one that was released in 2020, but it is a more evolved one.
</item 73>

<item 74>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
No, we’ve always turned down special deals just for Epic. We’ve always fought on the principal that all developers should be, you know, given the same
opportunities. One of the documents in evidence was a 2019 email I sent — right before Fortnite launched the Marvel season with all this amazing new content and
the Star Wars event featuring J.J. Abrams. Right before that, I sent an email to all the Google senior executives saying that we wanted to bring Fortnite to the
Google Play Store in time for that event, and we wanted them to allow us and all other developers to process certain payments and keep them all.

That was our proposal to Google in 2019. If Google had said yes to that, that would have been awesome for all developers — the Android ecosystem would have
become much, much stronger, and Google would be in a much better position in the smartphone industry than they are today. We would’ve never had a dispute
because the problem would have been solved.

It’s always been in Google’s power to solve this problem.
</item 74>

<item 75>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I played Marvel’s Avengers, too, and this isn’t that. It might seem like it’s going to be at first, because Midnight Suns makes the grave error of introducing
Iron Man and Doctor Strange as its tutorial characters, and these two might just be the most irritating characters in the entire video game. (I have beaten the
game, so I am allowed to make this call.) You must press on and give Midnight Suns time to win you over. Because it has so, so much more to offer than it may
appear in its first few hours.

Picture the romance and humor of Fire Emblem: Three Houses, combined with the high-stakes tactical battles of XCOM 2 — that’s what Midnight Suns becomes in its
mid-game and endgame. It’s a card-based strategy game, and each hero has their own customizable deck. I started off favoring Captain Marvel, Magik, and Blade,
simply because their moves and hilarious dialogue kept me entertained, but I soon realized that every single character has something exciting or unexpected to
bring to the battlefront.
</item 75>

<item 76>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
This investment alone means any time you buy a game built on Epic’s Unreal Engine, Tencent (and Sony) is getting a cut. Tencent is the biggest investor in
games, with thousands of tendrils across the industry — if you played something this year, Tencent was probably involved.

On a smaller scale, companies like Netflix and Devolver Digital have also dabbled in acquisitions recently. Devolver started buying studios in 2020, and it now
owns Croteam, Dodge Roll, Doinksoft, Firefly Studios, Nerial and System Era Softworks. Annapurna Interactive bought South African studio 24 Bit Games in
November. Netflix launched its Games division in 2021, and it’s already purchased four studios, including Oxenfree developer Night School and Alphabear company
Spry Fox.

Night School co-founder Sean Krankel told Engadget in June that the move to Netflix was a boon for the studio, providing financial security, a dedicated working
space and plenty of marketing support for its projects.
</item 76>

<item 77>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
Surprise! Valve has announced a new Steam Deck and — double surprise — we’ve already reviewed it. It might not look like a big change from the outside, but the
Steam Deck OLED is a thorough mid-cycle refresh of a machine that’s not even two years old. At the same time, Valve is also adjusting the configuration of its
entry-level model, making it a far more compelling option. Apologies to anyone who literally bought a Steam Deck yesterday.

At an event held for press prior to the device's launch, Greg Coomer, a product designer at Valve, called the new model "the definitive version of the Steam
Deck." He explained that the device contains many things the company wanted to include at the LCD model's launch but wasn't able to, along with some additions
based on community feedback.

As its name suggests, the most noticeable upgrade to the Steam Deck OLED is the display. The original Steam Deck had a 7-inch 800p LCD running at 60Hz.
</item 77>

<item 78>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
To survive after the Wii U, Nintendo had to bring together its console and handheld designers and create something unlike anything on the market, without
sacrificing what had gotten the company to that point. As the sun sets on the Switch, after an unprecedented run of success, along with arguably the best
entries in many of the company’s biggest franchises, we get Super Mario Bros. Wonder.

Like the Switch itself, Wonder is a collision between the traditional and the new. A game that’s the same as it ever was and nothing like Mario has ever been.

Super Mario Bros. Wonder will be released Oct. 20 on Nintendo Switch. The game was reviewed on Nintendo Switch using a pre-release download code provided by
Nintendo. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 78>

<item 79>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
Google will say that every Samsung Galaxy phone has “a competing app store right there on the homescreen,” even though Google apparently tried to quash that
store, too, fearing it could cost the company billions.

We caught Google trying to play the China card in a pre-briefing with press, reminding us that Epic is 40 percent owned by Chinese company Tencent — even though
Google itself allegedly considered teaming up with Tencent to eliminate the Epic threat. While the parties can’t argue it in court, Google can attempt to subtly
play the China card: “Google may ask a witness once about Tencent’s domicile,” reads one of Judge Donato’s orders.

In the same press briefing, Google suggested to journalists that Epic should have joined the company’s “User Choice Billing” program if it wanted an alternative
payment system, instead of suing. But that program didn’t exist until 2022, long after the lawsuit, and it only knocks 4 percentage points off Google’s fee.

When should we expect a jury verdict?
</item 79>

<item 80>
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
</item 80>

<item 81>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
What were your settlement talks with Google CEO Sundar Pichai like?

We can’t talk about content, but we met for an hour and had a professional discussion... in which we didn’t reach a settlement. We were rather far apart, let’s
say, because what Epic wants ultimately is free competition and fair competition for everybody, and the removal of the payments tie and removal of the
anticompetitive measures, which obviously leads to far better deals for consumers and developers.

What we don’t want is a special deal just for ourselves, and Google’s strategy so far as you’ve seen from all these deals has been to basically take out all
their potential competitors one at a time while they’re still weak and small, before they build up or unite into a formidable force. Epic’s not going to go
along with something like that and do a special deal just for ourselves.

You’ve said that a couple times, but the email that you accused Google of leaking suggested that Epic was interested in a special deal of some sort at that
time.
</item 81>

<item 82>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
I don’t know if that was on behalf of you and fellow developers. Can you tell us what that email was actually about?

Google didn’t leak the email; they leaked their ridiculously biased summary of it to Abner Li at 9to5Google. Don Harrison testified at trial that he didn’t
think Google leaked to the press. And then he was presented with a document including Google’s press team and Sameer Samat, head of all Android, basically
summarizing the articles that appeared as a result of Google’s leaking of our plans to the press.

So I was wondering if you could tell me what the email actually said.

Oh, it’s in evidence! This was the one I mentioned! Right before Christmas-ish 2019, we were planning to launch the new Marvel season with a bunch of Star Wars
content and its awesome lineup. I asked Google’s executives to let Fortnite come to the Google Play Store using our own payment method and to open up, you know,
using their own payment methods to all developers, not just Epic.
</item 82>

<item 83>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
One recent update saw it improve app launch times on both platforms. In the near future, Discord says people can expect a new “Midnight” dark mode the company
claims reduces battery consumption on devices with OLED screens, more functional notification tabs and a new search feature for the settings menu to make it
easier to find the exact option you’re looking to tweak.

Last but not least, the company says it will begin rolling out Premium App Subscriptions to eligible developers in the UK and Europe, following a launch that
began in the US a few weeks ago. On the subject of third-party apps, bots and plugins, the company said it’s in the process of exploring how to make those
accessible across nearly every part of Discord. It provided few details on the effort, but said the goal is to allow people to access their favorite apps and
bots without those experiences being restricted to select servers.

“We're experimenting with a few different things, but the goal is for developers to reach more people with the awesome experience they're building.
</item 83>

<item 84>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
The PDP Victrix BFG Wireless Controller for PlayStation 5, PS4, and PC in its Call of Duty: Modern Warfare II-branded black-and-gold design is on sale at Amazon
for $169.99 ($30 off). I know this controller looks very Extra (and it is), but it’s a very versatile DualSense alternative if you like FPS and fighting games.
It’s got multi-stage hair triggers, and its sticks and face buttons can be swapped out for an Xbox-style layout or as a six-button fightpad.

Verge Deals on X (formerly known as Twitter) / Join more than 51,000 followers and keep up with the best daily tech deals with @vergedeals Follow us!

Wireless gaming headsets, Laptops, and PC accessories

Asus ROG Flow Z13 $ 893 $ 1300 31 % off $ 893 $ 893 $ 1300 31 % off The ROG Flow Z13 is a gaming tablet with a detachable keyboard, kickstand, and plenty of
chops for QHD gaming.
</item 84>

<item 85>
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
</item 85>

<item 86>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
Unlike the last-gen model, the 2022 iPad sports a larger 10.9-inch screen, USB-C support, and a faster processor. Read our review.

The best ebook reader deals

The 2019 Kindle Oasis with 8GB of storage and ads is available for $199.99 ($50 off) at Best Buy. The 7-inch e-reader sports physical page-turning buttons and a
waterproof 300ppi E Ink display but lacks the USB-C support found in newer Kindles. Read our review.

The best smart speaker deals

The best smart display deals

Echo Show 5 (third-gen) $ 50 $ 90 44 % off $ 50 $ 50 $ 90 44 % off The new Echo Show 5 is just as small as its predecessor but features updated mics and a
speaker system that delivers double the bass and clearer sound quality.
</item 86>

<item 87>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Have you tried typing in gloves? Not easy.

Apple describes the new color in the most Apple way possible, “The finish features a breakthrough chemistry that forms an anodization seal to greatly reduce
fingerprints.” The company hasn’t perfected the wholly fingerprint-proof surface, but the new finish does an excellent job keeping things to a minimum.

Camera

Both new Pro models are built around Apple’s Liquid Retina XDR display. The 14-inch sports 3024 x 1964 pixels to the 16’s 3456 x 2234 pixels — both come out to
a pixel density of 254 ppi. The 15-inch Air, meanwhile, has a 224 ppi density. The 16-inch system’s display is largely unchanged from the 2021 model. It has a
1000 nit sustained brightness and 1600 nit peak with HDR (high dynamic range) content. For SDR (standard dynamic range) content, however, brightness has been
bumped up from a 500 to 600 nits max.
</item 87>

<item 88>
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
</item 88>

<item 89>
The Epic v. Google trial may come down to simple v. complicated (The Verge, 2023-11-07T15:00:40+00:00)
Both Epic and Google spent a long, long time on subtle lines of questioning. You really had to read between the lines to see that Epic was trying to make a
point about how Google’s 70/30 revenue split is probably based on an arbitrary decision Valve made two decades ago with Steam or how Google was trying to make a
point that Epic, too, likely believed that an app store provides more value than just payment processing and maybe deserves more money.
</item 89>

<item 90>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It was an ambitious promise, to be sure, but four years and a whole pandemic after the studio announced the long-awaited sequel at BlizzCon 2019, it’s here, and
it’s fantastic.

But Diablo 4’s marriage of tone, action, and role-playing isn’t what makes it so good. In addition to all of those other things, Diablo 4 is the best launch
we’ve seen for a new “living game” in recent memory.

With the likes of Destiny, Anthem, and even Diablo 3, it was clear from the start that there were some nuggets of potential. But being a fan meant slogging
through mountains of frustration just to taste a morsel of what you’d hope those games would become. Playing these games early on was a kind of gamble.

Diablo 4, however, is unlike any of those projects, because its systems were deep and nuanced from the start, enough to spend hundreds of hours growing your
character. And there is already loads of content to support that kind of time investment.
</item 90>

<item 91>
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
</item 91>

<item 92>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
In the past decade, Embracer grew its portfolio to cover more than 100 game studios, including Volition (Saints Row), Coffee Stain (Goat Simulator), Free
Radical Design (TimeSplitters) and Zen Studios (Pinball FX). The holding company also secured the rights to The Lord of the Rings in 2022, promising to turn it
into “one of the biggest gaming franchises in the world.”

Volition

In June 2023, Embracer announced a six-year, $2 billion funding deal had fallen through, and it was going to restructure — meaning, layoffs and studio closures.
Since this announcement, Embracer has shut down Volition, Free Radical Design and Campfire Cabal, it divested Goose Byte and it’s fired developers at Saber
Interactive. More than 900 people lost their jobs during these moves. Meanwhile, Embracer’s share price rose by 11 points in November.

This wasn’t the only layoff round of the year.
</item 92>

<item 93>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
This wasn’t the only layoff round of the year. Unity lowered its headcount three times in 2023, affecting about 900 jobs. In its quarterly financial results in
November, Unity reported a yearly revenue increase of 69 percent and it told investors, “We continued to manage costs well.”

Sony cut 100 jobs at Bungie, a company it bought for $3.6 billion in 2022. According to developers that are still there, Sony executives are attempting to use
this upheaval to wrest more control of the studio from Bungie founders and leaders.

Epic Games fired roughly 830 people this year, or 16 percent of its staff. This included significant job cuts at Mediatonic, the studio behind Fall Guys that
Epic purchased in 2021.

Mediatonic

“For a while now, we've been spending way more money than we earn,” CEO Tim Sweeney wrote about the layoffs.
</item 93>

<item 94>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
[Editor’s note: Every journalist in the courtroom agreed the jury was attentive; most were also surprised by the rapid verdict.]

They got it, they got it quickly, and they were able to pull apart what was going on and contrast it with the fiction of the story that Google was trying to
tell.

What was something that surprised you in the courtroom, something you heard come to light that you hadn’t heard before?

I’d suspected a lot of the practices that Google had, you know, since 2018 or so when we first started this, to such an extent that some folks would
occasionally call me a conspiracy theorist. It was really, really interesting to see that my understandings of what Google was doing behind the scenes were
actually true — you’re leaking our conversations to reporters to get negative stories written about us; you’re paying other developers off to convince them not
to launch their own stores; they were going around and paying carriers and OEMs secretly not to carry competing stores.
</item 94>

<item 95>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
Again, you can do that by clicking the “Add a Game” option on the bottom left corner in the Steam client.

“This is a very solid, unassuming but beautifully engineered pad, with Nintendo’s typically great ergonomics and switchgear. The D-pad is one of the best out
there, and those lovely, fat, responsive face buttons will give you SNES flashbacks in a good way” —Oli Welsh

Alternatively, if you don’t want to use Steam to play your games, relying on DS4Windows and its bevy of drivers is a free yet slightly advanced way to make
Windows recognize your Switch Pro wireless controller. Of course, that $19.99 8BitDo USB Adapter 2 that I keep referencing can come in handy here, too. After
plugging it into your PC and tethering wirelessly to it, you’re good to go — no fussing with apps required.

The Switch Pro controller is, unsurprisingly, a fantastic Switch controller.
</item 95>

<item 96>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Amazon’s fall Prime Day event is underway. For more deals we recommend across all categories, check out our full roundup here.

Amazon Prime Day is one of the best times of the year to save on a wide variety of video games. Titles released in the last few months are getting some decent
discounts (which still beats paying full price), and many older games from the last few years fall to their best bargain-bin prices (which is great for stocking
up on those “Man, I’ve been meaning to get around to that one” games).

Related The best October Prime Day deals available on Day 2

Here, we’ll go over all the best gaming deals we can scrounge up during Prime Big Deal Days across PlayStation 5, PS4, Xbox Series X / S, Nintendo Switch, and
PC. We’re also on the lookout for hardware deals on things like controllers, streaming peripherals, and the consoles themselves.
</item 96>

<item 97>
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
</item 97>

<item 98>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
All of the buttons, triggers, and sticks feel just as good to use as any modern controller from a console manufacturer.

Like several other 8BitDo controllers, this one can be thoroughly customized with its Ultimate software on mobile devices, or on PC. From there, you can remap
controls, assign buttons to its two rear paddle buttons, tweak the actuation sensitivity of its triggers, and adjust stick settings. The controller allows up to
three custom control schemes, which you can switch between with its middle “star” button.

The Ultimate controller ships with a charging dock, and nesting inside of that dock is a 2.4 GHz transmitter that makes it fast and easy to connect to a PC. The
dock makes for a convenient way to charge the controller, and you can switch between DirectInput and XInput by using a switch on its back, depending on the
requirements of each PC game.

8BitDo makes a pricier version of this controller with Nintendo-style face buttons called the Ultimate Bluetooth. They’re virtually identical, and it can work
via 2.4 GHz with PC, too.
</item 98>

<item 99>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
It’s certainly a system that’s likely to last you a while. It’s true that Apple is currently on a one-year upgrade cycle for it first-party M-series chips, but
it’s genuinely tough to imagine and advanced as pronounced as the one it made from Intel to in-house silicon happening any time soon. There’s no such thing as a
future-proofed laptop, so the best you can hope for is one that will give you good mileage. That certainly applies here.

Along with building new chips, Apple has spent the last few years listening to consumers in a way it hadn’t for decades. That means finally updating the camera,
building a better keyboard (the class action settlement probably tipped the scales as well) and ditching the well-meaning but ultimately ineffectual Touch Bar
altogether.
</item 99>

<item 100>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
And if you have, our thanks. Now, let’s get on with the news.

Most read

Altman backs teen entrepreneurs: Sam Altman is among the backers of an AI startup, founded by two teenagers, that’s aiming to assist businesses in automating
workflows in “previously unexplored” ways. Manish writes that Induced AI, founded this year, lets businesses input their back-office tasks in plain English and
converts the instructions to pseudo-code in real time.

Google unveils new hardware: This week was Google’s annual hardware event, where the search and consumer tech giant showed off what it’s been working on.
Christine wrote up a thorough roundup of the news, which included updates on the Pixel 8 and Pixel 8 Pro, Pixel Fold, Android 14, Pixel Buds, Google Assistant,
Bard, Pixel Watch 2 and other goodies.
</item 100>

<item 101>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—M. Myers

18. Shadow Gambit: The Cursed Crew

Developer: Mimimi Games

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Shadow Gambit: The Cursed Crew may very well be the most bittersweet entry on this list. It is, for my money, one of the best games to be released in 2023. It
is also the swan song of Mimimi Games, one of the most underappreciated studios making games throughout the last decade. Mimimi announced its planned closure
only two weeks after releasing its final game. This makes The Cursed Crew its swan song. It is also the team’s magnum opus.
</item 101>

<item 102>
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
</item 102>

<item 103>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
For developers, this means the device has the same performance targets as the original and there’s no need to create games specifically for the new hardware. In
the end, the device weighs about 30 grams less than the original model, or the equivalent of five quarters.

Engadget

In use

Which leads us to the bad news for my tiny hand gang. The Steam Deck OLED is the same monstrous size as the original: 11.7 inches long, 4.5 inches tall and
nearly 2 inches thick. The thumbsticks on the new model are actually 1mm taller than the first version. This was one of my main complaints about the Steam Deck
when I first reviewed it: I have smaller-than-average hands, and the Steam Deck looks and feels absolutely ridiculous when I’m holding it. It’s just massive, no
matter how long my manicure gets. However, the OLED model feels more balanced than the original. It’s less top-heavy, and it does technically weigh less.
</item 103>

<item 104>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
If you have a sober eye and look around at the entertainment landscape at other places that are able to celebrate improv and celebrate spontaneous comedy,
whether on Game Changer or Make Some Noise and things that push the envelope and play with the form — or even, one of my favorite things to do with Dimension 20
is taking improv comedians, who their entire creative life has been around following game, comedic beats, very in that UCB sketch structure, and let them open
their narrative wings and really dip into storytelling in a way they often don’t get an opportunity to do on stage. So on the one hand, yes, very much impostor
syndrome, and Oh, something that nice can’t be true. And then on the other hand, I do recognize the rare air we are breathing with having a space like this, so
that’s really wonderful.

I wasn’t completely certain that you’d slipped some stealth reveals into the announcement video, but I figured it was pretty likely. Which of them are you most
looking forward to?
</item 104>

<item 105>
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
</item 105>

<item 106>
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
</item 106>

<item 107>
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
</item 107>

<item 108>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
Sony has been subtly expanding its roster — more subtly than Microsoft, at least — over the past three years, and it’s also made heavy investments in studios
like Epic Games and FromSoftware.

With this lineup, Sony is betting heavily on ongoing games, and it has 12 live-service titles in production right now, on top of Bungie’s Destiny franchise.
These include Haven’s Fairgame$ and a multiplayer Horizon title from Guerilla.

“By expanding to PC and mobile, and… also to live services, we have the opportunity to move from a situation of being present in a very narrow segment of the
overall gaming software market, to being present pretty much everywhere," Sony Interactive Entertainment president and CEO Jim Ryan said in 2022.

For the companies at the top, total domination is the goal.

Even still, Tencent is bigger than both Sony and Microsoft.
</item 108>

<item 109>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
This speaks to its comfort and value, and that Microsoft has released enough colors to satisfy varying tastes in design. It also helps that it’s usually around
$50 (depending on the color), and that it just works with most PC games. Regardless of the Windows PC game client, there are no extra steps for setting it up.

This controller is a refined version of Microsoft’s Xbox One wireless model, with added texture around its grips, plus a capture button in the middle. It can,
of course, connect to Xbox consoles, and to PCs that have Bluetooth. One universally positive change from the older version is that, if you want to connect via
a cable for wired play, its connector port is the more ubiquitous USB-C instead of Micro USB. It also has a 3.5mm headphone jack for private listening, though
it can only be used if your controller is wired into your PC, not wirelessly.
</item 109>

<item 110>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
That's a $30 discount. Both the USB-C and Lightning models are on sale; the latter is compatible with Apple's iPhone 15 series as well as numerous Android
phones. We gave the Backbone a positive review last year, and we recommend it in our guide to the best gaming handhelds: It's more cramped than a traditional
gamepad, naturally, but it has all the requisite buttons to play modern games, it's extremely easy to set up and it works well for remote streaming from your
console or PC. If nothing else, it's a much better value than the PlayStation Portal.

PlayStation, Xbox and Switch video game sales

If you're all set on the hardware front, a truckload of PlayStation 5, Xbox Series X/S and Nintendo Switch games have dropped in price for Black Friday too.
Both Sony and Microsoft have rolled out holiday sales on their respective digital storefronts, while a number of physical games are down to new lows at Amazon,
Best Buy and others.
</item 110>

<item 111>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
What’s more, Larian had two years of player feedback with which to build its new masterpiece. That masterpiece launched in August, and it garnered the kind of
attention that catapults a game from niche interests to widespread acclaim.

Old CRPG fans finally came home, the Mass Effect generation has discovered a new kind of RPG to sink its teeth into, and D&D fans have found an exceptional
digital version of their beloved tabletop game to play alone or with their party in co-op.

Like a good DM, Baldur’s Gate 3 teases out story beats that feel personal to you, cleverly luring you into experiences that seem like they wouldn’t make sense
in anyone else’s campaign. Every act delivers quiet, memorable character moments and anxiety-inducing battles. All of these situations feel organic, allowing
Baldur’s Gate 3 to replicate, perhaps as closely as a video game can, Dungeons & Dragons’ best feature: the intoxicating sense that anything could happen at any
moment.
</item 111>

<item 112>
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
</item 112>

<item 113>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
That said, its contrast, colors and motion performance will still be a significant upgrade if you’re upgrading from a more basic LED TV. LG’s new B3 TV promises
a cleaner webOS interface, but it’s priced a good way higher as of this writing. If you want an OLED TV for less than $1,000, the B2 should be a better value.

Hisense U6K

If you want a more affordable TV, the Hisense U6K is also on sale, with the 55- and 65-inch models down to $400 and $548, respectively. We’ve seen these deals
before, but each matches an all-time low. The U6K is has received generally positive reviews around the web, as it's one of the few budget-level sets with
quantum dots, full-array local dimming and a mini-LED backlight. All of that should help it deliver better contrast and color volume than most TVs in its price
range.
</item 113>

<item 114>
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
</item 114>

<item 115>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
wasn’t consigned to the newcomers, though. Larian Studios, fresh off two years of early-access development and riding the reputation it had garnered from
Divinity: Original Sin 2, saw fit to release a role-playing game in which you can kill off nearly every main character the moment you meet them. Remedy
Entertainment — let’s be honest, this group has always been strange — made a sequel that’s equal parts horrifying, hilarious, fun, and fabulous. And Nintendo?
Well, Nintendo had another banner year. That’s no surprise. The real surprise? It finally let go, and let players toy with the digital molecules of its most
revered series. More on this below.

As the year comes to a close, it’s intoxicating to see developers of all sizes, in every genre, with every tier of budget, mining the depths of interactive
design, branching this way and that as they follow their respective veins of gold. They’re nowhere near the bottom of that particular expanse, of course — and
that’s a heartening thought.
</item 115>

<item 116>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Currently, more than 10,000 titles on Steam fall under the playable or verified labels, with more added every day.

When will the Steam Deck OLED be available?

The Steam Deck OLED will go on sale on November 16th at 1pm ET, and Valve has units ready to ship that same day. The company has lowered the price of its LCD
lineup and will sell through its backstock of 64GB and 512GB models until they’re all gone. It’ll continue selling the 256GB LCD model at a reduced price of
$400, while the 512GB OLED model will cost $550 and the 1TB OLED model will cost $650. There’s also a limited edition 1TB OLED version priced at $680 that comes
with a special carrying case, a translucent gray body and orange accents.

Valve

Wrap-up

According to the developers I spoke with at Valve, this is the definitive version of the Steam Deck.
</item 116>

<item 117>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
For users, we don’t want them to be gated from having these custom experiences at their fingertips,” Cherry Park, director of product marketing at Discord, told
Engadget. “In terms of the way we architecture and build it, there are a couple of solutions. Some are easier, some are more difficult, and you're going to see
us experiment with a few of them over the next few quarters.”

Discord promised to share more about its efforts around app portability in the near future. In the meantime, Nitro subscribers will get a chance to test new
features before they become available to the public.

Update, October 20, 2023, 11:20 AM ET: This story has been updated to note that these feature are rolling out in the coming weeks, not this week as the post
originally said. We also removed a mention that Discord would automatically delete potentially sensitive content from strangers. This was originally part of a
briefing we received on the new features, but it was not included in the final release.
</item 117>

<item 118>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
GPU updates were the centerpiece of the news for several reasons. One is a feature the company calls Dynamic Caching. Apple writes,

With Dynamic Caching, only the exact amount of memory needed is used for each task. This is an industry first, transparent to developers, and the cornerstone of
the new GPU architecture. It dramatically increases the average utilization of the GPU, which significantly increases performance for the most demanding pro
apps and games.

More simply put, the idea is allocating just the right amount of local memory to a given task. It’s something Apple has been working on for a while. The other
two additions should be more familiar for anyone who’s spent time behind a game controller. The first is ray tracing, a feature designed to bring added realism
to the gaming experience, though more accurate depictions of lighting and reflections.

That feature is now hardware-accelerated, along with mesh shading. The triangle computer shader makes processing complex geometrical images more efficient.
</item 118>

<item 119>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The OLED screen makes for a fancier Steam Deck, but it’s the battery life (and some tweaks throughout the design to carve out more of it) that lets Valve’s new
handheld truly deliver on its promise of a portable gaming PC.

All the tiny, delightful improvements of Steam Deck OLED

Since the original Steam Deck launched, Valve has been improving the hardware through updates — its team estimates around 300 to date. That will continue with
both the Steam Deck OLED and the original Steam Deck, the latter of which will get a fresh BIOS update to align itself with some of the former’s upgrades. The
original device will see some battery life improvement; just don’t expect the OLED model’s jump of 30-50%.

Some changes — even smallish ones — demand new hardware. And so, alongside the big improvements, Valve has made a gaggle of minor physical upgrades with its new
iteration.
</item 119>

<item 120>
Fortnite is the latest game to entice players with a portal to the past (TechCrunch, 2023-10-30T19:18:39+00:00)
Nostalgia sells in 2023

Epic’s decision to turn back the clock might seem small to anyone who hasn’t dropped in off the Battle Bus, but it’s an interesting reflection of the state of
gaming right now. Games — and gamers’ tastes — are increasingly following the wider entertainment trend of digging up familiar stories and repackaging them.

Game developers seemed to believe for a time that cutting-edge graphics and hyper-realism were what consumers really wanted, but gamers’ appetites have trended
toward retro visuals, nostalgia and familiar game worlds more and more. That lower bar for visual fidelity also opens the doors for inventive indie games that
don’t rely on big budgets to shine, but the world’s biggest game developers are riding the wave too.

This year’s hit new Zelda game Tears of the Kingdom literally built a new game on top of the old one and remains a strong contender for Game of the Year.
Competition is stiff though, more so now that Nintendo just casually dropped Super Mario Bros.
</item 120>

<item 121>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The improved 90 Hz refresh rate falls short of the Asus ROG Ally’s 120 Hz, though it’s worth considering that the higher the frame rate, the faster the battery
drain — assuming you can even spot the difference between 90 Hz and 120 Hz.

You know what’s more interesting than a list of technical specs? Actually seeing the screen. It’s gorgeous. On Sunday morning, I picked at Sega’s Like a Dragon
Gaiden: The Man Who Erased His Name while watching football and Christmas movies with my family. The new Yakuza game looks fantastic on high settings at 60 fps,
its night sequences flaunting the OLED’s dark blacks and the abundance of neon signage showcasing the HDR.

I got so distracted pulverizing bad dudes that it took me some time to notice the Steam Deck OLED’s most welcome feat. When playing AAA games on the original
Steam Deck, I had always kept the handheld plugged into an outlet. But with the OLED model, a couple of hours had passed before I realized I’d forgotten to
connect the charger.
</item 121>

<item 122>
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
</item 122>

<item 123>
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
</item 123>

<item 124>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
He found the iMac to be lacking and not necessarily worth the upgrade from the 2021 model, excepting the M3 chip, which brings “impressive” performance gains
over the already-powerful M1. As for the M3 Max MacBook Pro, Brian reports that, at $2,500 (plus some pricey add-ons), it successfully splits the difference
between the Mac Studio and MacBook Air.

Mozilla bets on a decentralized future: Sarah spoke with Mozilla senior director of content Carolyn O’Hara, who outlined Mozilla’s strategy where it concerns
the “fediverse” — a collection of decentralized social networking applications, like Mastodon, that communicate with one another over the ActivityPub protocol.
The idea, O’Hara said, is to rethink social networking from the ground up.
</item 124>

<item 125>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
It performs best in a PC with a PCIe 4.0 motherboard or in a PS5 (with a requisite heatsink). $70 at Amazon (1TB, with heatsink)

The Western Digital WD_Black C50 Storage Expansion Card for Xbox Series X / S consoles is selling for a new low price of $124.99 ($25 off) at Amazon.

Tabletop games

Catan $ 27 $ 49 45 % off $ 27 $ 27 $ 49 45 % off The iconic board game classic that has players strategically competing and trading for resources. $27 at
Amazon$29 at Target

Happy Salmon is selling for just $8.63 ($4 off) at Amazon. The kid-friendly party card game by the Exploding Kittens creators is something you can play to
completion in just a few minutes. It’s a great ice breaker for adults and children alike, getting everyone out of their seats and quickly causing a raucous.
</item 125>

<item 126>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
After more than a decade of going on and on about the “board gaming renaissance,” it’s safe to say that tabletop role-play is finally having its moment in the
spotlight. But while Dungeons & Dragons’ OGL fiasco has clearly lit a fire under many players eager to make a change, the fact of the matter is that a sizeable
cohort of writers and designers have been toiling away at excellent games for years now. Their tireless efforts have yielded a bumper crop of excellent, some
might say genre-defining, TTRPGs. Just like board games, a few modern classics have also cropped up: Look no further than The Quiet Year and The One Ring, both
making their second appearance on this list.

Just as before, Polygon asked nearly two dozen writers, designers, presenters, actors, and personalities from around the world of tabletop gaming to share with
our readers the TTRPGs that made an impact on them and their players this year. Here’s what we found.
</item 126>

<item 127>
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
</item 127>

<item 128>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
If you don’t want to change out batteries, we recommend this $44.99 8BitDo dual controller charging dock, which includes two rechargeable battery packs, enough
for two controllers.

Microsoft’s Xbox Elite Series 2 builds on the excellent foundation of Microsoft’s Xbox controller with features that enthusiast gamers may appreciate. It
features swappable stick caps and directional pads, adjustable tension for its analog sticks, and customizable back paddles. It also ships in a nice zip-up
case. If you want more buttons and tweakable settings in a controller, this might be worth its $178.99 price. This model is compatible with Xbox and PC.

If you don’t need all of the extra accessories that come with the Elite Series 2, Microsoft makes a cheaper Elite Series 2 Core. If you decide later on that you
want the paddles, zip-up case, and swappable sticks, you can buy this third-party kit on Amazon for $22.99.
</item 128>

<item 129>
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
</item 129>

<item 130>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
But if you do want to see a vision of a future that Epic would accept, look no further than this letter it sent to state attorneys general — laying out a
settlement that would basically prohibit Google from doing the anticompetitive things that Epic claims it did.

There’s also this tweet from Sweeney:

Google wouldn’t tell The Verge if it’s offered Epic any kind of settlement yet.

Why if I just want the dirty laundry on both these companies? You promised dirt...

Oh, it could get good.

The allegations made before trial suggest Google was playing loads of dirty tricks with names like “Project Hug,” “Project Agave,” and “Project Banyan”, with
Epic claiming it’s seen evidence Google was paying off game developers and phone makers not to abandon its app store — to the tune of hundreds of millions of
dollars. Google allegedly even toyed with the idea of buying Epic to keep Fortnite from inspiring other game developers to abandon ship.

Plus, there’s evidence Google deleted potentially incriminating messages to keep them out of a court’s hands.
</item 130>

<item 131>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It is also the team’s magnum opus.

Set in a tropical world of zombie pirates, religious fanatics, and talking ships, The Cursed Crew sees you traveling freely across an archipelago as you revive
your undead crew, deploy them on dioramic worlds constituting some of the finest level design in video games to date, and dispatching enemies with a mixture of
tactical stealth and supernatural abilities. Taken at a distance, this mixture is undeniably niche. But seen up close, The Cursed Crew is as potent a creation
as we’ve seen since 2016’s Shadow Tactics: Blades of the Shogun or 2020’s Desperados 3, which respectively established and cemented the studio’s brilliant
design chops. I’ll miss Mimimi — but I can’t imagine a better farewell. —M. Mahardy

17.
</item 131>

<item 132>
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
</item 132>

<item 133>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
The first thing to know about the Steam Deck OLED is that it’s not the Steam Deck 2. The Steam Deck OLED is a mid-cycle refresh from Valve, similar to the
Switch OLED upgrade, but there’s a lot more going on internally here. Its screen is better, its battery life is better, its thumbsticks are better, the haptics
are better, and its chip and thermals are better. One thing that hasn’t changed is its form factor — this is still one of the biggest babies on the handheld
block.

The new Steam Deck’s main upgrade is its OLED screen, which replaces the original LCD and, crucially, has native support for HDR and faster frame rates. The
OLED also has smaller bezels, making the display larger at 7.4 inches, compared with the original 7-inch screen.
</item 133>

<item 134>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
This was a year of upheaval in video games. The industry has shapeshifted over the past 12 months, and it’s not all due to Microsoft’s lengthy acquisition of
Activision, Blizzard and King. While Xbox executives were defending the legality of a $69 billion deal that would create the third-largest video game studio in
the world, smaller companies were firing staff and shutting down entire teams, even amid fervent collective-bargaining efforts. It’s been a wild ride.

In 2023, the main factors molding the video game landscape were consolidation, layoffs and unionization, with each of these phenomena feeding into each other.
This past year, the video game industry shrank, even as it grew financially.

Consolidation

When Microsoft's purchase of Activision-Blizzard-King was finally approved on October 12, 2023 after nearly two years of regulatory hurdles, it became the
world’s third-largest video game studio by revenue.
</item 134>

<item 135>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
What would you say the differences are between the Apple and Google cases?

I would say Apple was ice and Google was fire.

The thing with Apple is all of their antitrust trickery is internal to the company. They use their store, their payments, they force developers to all have the
same terms, they force OEMs and carriers to all have the same terms.

Whereas Google, to achieve things with Android, they were going around and paying off game developers, dozens of game developers, to not compete. And they’re
paying off dozens of carriers and OEMs to not compete — and when all of these different companies do deals together, lots of people put things in writing, and
it’s right there for everybody to read and to see plainly.

I think the Apple case would be no less interesting if we could see all of their internal thoughts and deliberations, but Apple was not putting it in writing,
whereas Google was. You know, I think Apple is... it’s a little bit unfortunate that in a lot of ways Apple’s restrictions on competition are absolute.
</item 135>

<item 136>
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
</item 136>

<item 137>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
We test dozens throughout the year. Check out our Best Laptops, Best Cheap Laptops, Best Linux Laptops, and Best Gaming Laptops guides for more options.

Nintendo Switch OLED Photograph: Nintendo

The Nintendo Switch OLED (8/10, WIRED Recommends) typically sells for $349, but this bundle includes a digital download of Super Smash Bros. Ultimate as well as
a three-month Nintendo Switch Online membership. Those extras usually cost $60 and $10, respectively, so it's like you're getting $70 worth of bonuses for free.

We like the 14-inch version of this laptop, which features most of the same components. You get an AMD Ryzen 7 (7730U) processor, 16 gigabytes of RAM, and 512
gigabytes of storage with a 16-inch touchscreen. That's plenty of power for just about everything, and the large screen is nice for editing photos and browsing
the web. It's not a good choice if you're a video editor or gamer, but it'll do for the rest of us.
</item 137>

<item 138>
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
</item 138>

<item 139>
The best gifts to level up a home theater (Polygon, 2023-12-13T16:30:00+00:00)
If you buy something from a Polygon link, Vox Media may earn a commission. See our ethics statement .

The call of the couch gets stronger every year as new gadgets, movies, TV shows, and streaming services launch. As such, you may find yourself considering how
to curate a space to watch coveted new (and old) releases that doesn’t involve leaving the house, or paying for tickets and reserved seating. You’ll still have
to spend money on snacks, but not nearly as much.

A high-quality home cinema setup summons the most compelling parts of the silver screen into your own living room. Whatever it is you want to watch, upgrading
your home theater hardware and related accessories can enhance your viewing experience.

LG C3 OLED TV

A TV is the beating heart of the home theater experience, and the LG C3 is a compelling sell for cinephiles who want the best possible video quality.
</item 139>

<item 140>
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
</item 140>

<item 141>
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
</item 141>

<item 142>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
“The Xbox wireless controller just works for me — it fits right in my hands, the texture feels just right, and it’s not too heavy” —Nicole Carpenter

Beyond PC compatibility, the Xbox controller boasts native compatibility on Steam Deck, plus recent versions of Android and iOS. So, whether you have a phone or
tablet, this controller can easily connect via Bluetooth. A growing number of mobile games support it, too, and it works like a charm with the Xbox Game Pass
game streaming app.

It can work on even more platforms if you purchase 8BitDo’s clever $19.99 USB Adapter 2. With it, you can use the Xbox controller on your Nintendo Switch. In
addition to Switch support, this USB adapter lets you easily connect your Xbox controller to other devices, like Mac, Raspberry Pi, and more.

The biggest downside to the Xbox controller might not bother you: It requires two AA batteries, though on a positive note, the battery life is around the
40-hour range, depending on usage.
</item 142>

<item 143>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Playing the Steam Decks back-to-back highlighted another significant quality-of-life improvement: heat management. My palms have gotten toasty playing the OLED
model, but they haven’t broken a sweat like they often do with the original. The new fan may be larger, but it’s not any louder, and it clearly works a treat.

The Steam Deck OLED has a new Wi-Fi 6E module and improved antennas that should enable faster downloads for anyone with a compatible router. I don’t have a 6E
router or multi-gigabit Wi-Fi, but with a regular Wi-Fi 6 router, the top download speed I saw on the new Steam Deck was 562mbps, which was about 10 percent
faster than the old Steam Deck, and 10 percent slower than the speeds I get on my MacBook Pro. The device uses Bluetooth 5.3 and adds a dedicated antenna, which
should improve functionality when using Wi-Fi and Bluetooth at the same time.
</item 143>

<item 144>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
This is a story, broken into pieces, we learn. One that ended badly before. One that will likely end badly again. Will you still put it together?

Alan Wake 2 is full of words but few are in order. It is set in places of confused geography, full of people who don’t quite belong, in rooms that might be
different each time you enter them. Alan Wake 2 is wrong, and you must make it right, if you can.

Remedy Entertainment’s assured masterpiece is less about stories and more about dreams — the way they can slip from frightening to absurd at a moment’s notice,
about how we can get lost in them, learning from our experiences or succumbing to insecurities. How video games can mimic their shape, or lack thereof.

It is about repetition, and the way we find meaning in stories and people and places by returning to them over and over, wondering if we changed or they did.
</item 144>

<item 145>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
We strongly recommend OnePlus’ magnetic keyboard, which is also on sale for $100 ($50 off), however, if you purchase directly from the company's website, you
can get the keyboard bundled for free.

The 9th-gen iPad (8/10, WIRED Recommends) is our favorite iPad for most people, even though it's one generation behind. Aside from costing less than the current
10th-gen model, it is still compatible with the same accessories as the first-gen Apple Pencil. It retains the physical Home button with Touch ID at the bottom
of the screen.

Pixel Tablet Photograph: Google

Google's Pixel Tablet (7/10, WIRED Recommends) is part tablet, part smart display. It comes with a charging dock that doubles as a speaker, so you can pump out
the tunes and get answers from Google Assistant at a moment's notice. Take it off the charger and you get a full Android tablet experience.
</item 145>

<item 146>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
The updated display is the highlight of the device, while things like faster charging, improved antennas and smoother haptics are welcome bonuses. More
importantly, this is Valve renewing its commitment to portable PC gaming, and that’s a relief to see. The Steam Deck is the granddaddy of handheld PCs and Valve
has the resources to continue innovating in this space. For now, the OLED model is a half-step toward the Steam Deck 2, which may be the final version of the
device — unless Valve finally learns how to count to three.
</item 146>

<item 147>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Microsoft Activision: What does deal mean for gamers? Published 14 October

Image source, Getty Images

Microsoft has sealed its long-awaited deal for Activision Blizzard, and it's paid $69bn (£56bn) for the privilege.

That's a lot of money, but what does the deal actually mean for people the next time they pick up a video game?

Will Call of Duty still be on PlayStation?

This is the big question fans keep asking.

Call of Duty is one of the biggest-selling video game franchises of all time, ranking behind just Mario, Tetris and Pokemon.

The good news for Sony fans is it will be 2038 before it's even possible that the game could be an Xbox exclusive.

That's because Ubisoft has signed a deal giving it "cloud gaming" rights for every Activision Blizzard game, past and future, for 15 years.
</item 147>

<item 148>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
There’s no better controller for the PS5 than this one. It’s a good controller for using PS Remote Play, too. When it’s connected to an Android device for a PS
Remote Play session, the DualSense supports adaptive triggers in games that take advantage of the feature.

8BitDo’s $19.99 USB Adapter 2 also works perfectly with the DualSense, letting you play games on your Switch with it once it’s paired. I preferred to play
Splatoon 3 with my PS5 controller’s analog stick arrangement. Heck, it even supports gyroscopic camera movement, just like the official Switch controllers.

Just like Microsoft, Sony also has its own pro-grade controller. It’s the $199.99 DualSense Edge, which is compatible with the PS5. It’s tempting to call out
its similarities to the Xbox Elite Series 2, of which there are plenty, but it’s more helpful to speak about how it differs. For one, its stick modules can be
replaced entirely — a move that makes the DualSense Edge a little more user-repairable.
</item 148>

<item 149>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$50 at Best Buy

Google Nest Hub (second-gen) $ 60 $ 100 40 % off $ 60 $ 60 $ 100 40 % off The second-gen Nest Hub is Google’s smallest smart display, with a seven-inch
touchscreen that can automatically adjust itself to the lighting in your room. What’s new in the latest version is its ability to automatically track your sleep
patterns with its Soli radar chip. Read our review. $60 at Walmart

The best gaming deals

Sony InZone H9 $ 245 $ 300 18 % off $ 245 $ 245 $ 300 18 % off The H9 is at the top end of Sony’s InZone gaming headsets. It features active noise cancellation,
compatibility with both PCs and the PlayStation 5, and can simultaneously connect to two devices (one over 2.4GHz wireless and one over Bluetooth).
</item 149>

<item 150>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
The range still tops out at $649, but you’re getting a lot more for your money: All of the hardware improvements, 1TB of storage instead of 512GB and an
improved carry case that can pop out into a slimmer shell that’s smaller and easier to fit in a bag. As mentioned, it also has the same anti-glare etched glass
as the outgoing 512GB LCD model.

Finally, there’s also a Limited Edition version of the 1TB model, with a translucent shell and a customized carry case, which will be sold at $679. We imagine
stocks will not last very long, as it looks pretty rad:

Valve

While there are no concrete updates on future hardware developments, Valve engineer Pierre-Loup Griffais noted that, so long as interest in handheld gaming
remains high, the company has "plans for successive generations of handhelds." For now, Griffais explained, it's important to Valve that developers don't need
to "split their attention" between different performance targets.
</item 150>

<item 151>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
(Parts will once again be sold through iFixit.) However, I did enjoy the new power supply, with its faster charging (45 minutes gets you from 20% to 80%) and
2.5-meter cable that stretches the length of my couch.

One small, charming detail: The carrying case now has a tinier carrying case within it. If you want to be extra cautious, stick to the original bulky case. But
if you need to toss the Steam Deck in your backpack for a day trip? Go with the slim case that has funny little thumbstick nipples!

All of the tweaks, large and small, amount to a perfect handheld — made better by the price, which remains the same as the original Steam Deck available today,
just that the OLED will come with more stuff.
</item 151>

<item 152>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
Microsoft owns nearly 40 developers and it bought a chunk of those in the past five years. The Xbox umbrella covers 343 industries, Arkane Studios, Bethesda,
Compulsion Games, Double Fine Productions, id Software, Infinity Ward, Mojang Studios, Ninja Theory, Playground Games, Tango Gameworks and Turn 10, among dozens
more.

Charley Gallay via Getty Images

With these studios at its back, Microsoft is leaning hard into cloud gaming while attempting to build a device-agnostic ecosystem powered by the Xbox brand.
These moves are designed to unlock the mobile market even more, putting Xbox games on all devices, everywhere, all the time.

Still, Sony is bigger than Microsoft by revenue. Though Microsoft is often the face of the game-studio acquisition spree, Sony is the owner of 21 development
teams, including Bungie, Guerrilla Games, Haven Studios, Housemarque, Insomniac Games, Media Molecule, Naughty Dog and Sucker Punch Productions.
</item 152>

<item 153>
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
</item 153>

<item 154>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Here are the best Prime Day deals we could find gathered in one place.

Amazon's second Prime Day-like sale event for 2023 kicked off in the wee hours this morning, and it's turning out to be a great opportunity to get holiday
shopping done early. Or, if you missed out on any of the deals from Prime Day in July, this year's "Prime Big Deal Days" will let you make up for that. The sale
has brought back many of the same steep discounts we saw during the summer as well as new sales. We've also put together category roundups for deals on
headphones, tablets, TVs, video games and other gadgets.
</item 154>

<item 155>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
And when we tried to bundle Fortnite with other smartphone manufacturers like OnePlus and carriers of all sorts, they told us they couldn’t do a deal because
Google had done a secret deal with them.

It was really disconcerting to see the extent of bad faith efforts that were going on in a company of Google’s size. You’d think a trillion-dollar company would
develop to the point where they have pretty respectable processes and leadership structures that provide a check and balance against wrongdoing, but they were
rampantly destroying all their chats on these topics.

You’d see long conversation threads would start to get into a spicy antitrust issue, and suddenly somebody points out the history’s on and the chat goes silent.
They just turned it off to have the documents destroyed. It was great to see that all called out in detail.

Any particular evidence where you’re like, “Oh wow, I never saw that, and now that specific thing came out for the world to see”?

As an employee of Epic, I’ve not been able to see Google’s internal documents until the trial started.
</item 155>

<item 156>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
The immediate reality is a bit of a mess and a little complicated, but this, Valve says, will be the Steam Deck line-up moving forward:

256GB Steam Deck LCD ($399)

512GB Steam Deck OLED ($549)

1TB Steam Deck OLED ($649)

As a result of the changes, the 64GB LCD Steam Deck (previously sold at $399) will drop to $349, and the 512GB LCD (previously $649) will drop to $499. Once
Valve sells through its inventory of both, those lines will be discontinued. Valve says it will continue to support all LCD models with software updates.

So, the long-term lineup starts at the same $399 price, which gets you the old LCD Steam Deck, but with 256GB of storage instead of 64GB. The new step-up model
costs $20 more at $549, but comes with an OLED display and the improvements outlined above, plus double the storage.
</item 156>

<item 157>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I went into Tears of the Kingdom thinking I wouldn’t build much — I’d just follow the story and get through it; I left feeling like a genius engineer, building
all manner of bizarre contraptions (but mostly long bridges) to sail through skies and trundle over mountaintops.

I still catch my breath remembering that first time diving deep into the darkness of the Depths — the amazement I felt upon discovering a whole other world
underneath the one I knew, filled with skeleton horses and gloom-splattered Bokoblins.

And I remember when I realized where Princess Zelda really was… and then, many hours later, learning where she really was.

I never wanted to stop playing Tears of the Kingdom. I did stop, eventually — the year of 2023 in video games has spoiled us all with hearty meals and sweet
desserts — but I never stopped thinking about it. Every now and then, I picked my Switch back up to seek out another Lightroot, or solve another shrine’s
puzzle, until there were none left.
</item 157>

<item 158>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It streams in 4K, supports HDR color, and is compatible with Alexa.

Games and gaming accessories

Mass Effect Legendary Edition $ 12 $ 60 80 % off $ 12 $ 12 $ 60 80 % off A compilation of the first three Mass Effect games repackaged and optimized for 4K with
reduced load times, improved performance, and various gameplay tweaks. $12 at Amazon (Steam code)

Samsung Evo Select microSD card (512GB) $ 25 $ 35 29 % off $ 25 $ 25 $ 35 29 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $25 at Amazon

Staff favorites and miscellaneous tech

ChomChom pet hair remover $ 20 $ 32 38 % off $ 20 $ 20 $ 32 38 % off The ChomChom is a reusable cat and dog hair remover that works great for furniture.
</item 158>

<item 159>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
It’s less top-heavy, and it does technically weigh less. These small adjustments have made a noticeable difference during my playtime, and the device feels
slightly more manageable as a handheld — or maybe I’m just too distracted by all of its bright, pretty colors to care about the cramping in my palms.

The thumbsticks on the new handheld have an improved texture that shouldn’t turn gray after a few months’ use, and they feel perfectly serviceable. In my
hands-on time so far, I've found that the OLED touchscreen responds immediately to input, and the haptic feedback on the built-in trackpads feels even more
precise, populating in reactive pin-pricks under the textured plastic.

I spent a few cozy nights on my couch swapping between the LCD and OLED Steam Decks, and honestly, after I’m done with this review, I’ll probably retire my
original model. The Steam Deck OLED is sharper and more responsive; indie games, AAA games and plain old Steam menus look so much better on the new hardware.
</item 159>

<item 160>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
When asked about the potential for future hardware — like a return of the Steam Machine or an updated Steam Controller — there were no firm updates, but there
does seem to be something happening. Griffais agreed that enabling the Steam Deck to work as a hybrid living room console was a "side goal" of the team, and
noted that everything Valve does to improve SteamOS will benefit other devices. Coomer added that Valve is still working internally on "a bunch of controllers
and prototypes." If SteamOS is being used on larger displays, the team would want to augment that experience with better input options. "We don't have any
announcements on that front, but it's why we're building prototypes and thinking about the future there," Coomer said.

The Steam Deck OLED will be available to order on November 16th at 1PM ET. Valve expects units to begin shipping as soon as orders start to roll in. The updated
pricing on the existing LCD models is already in effect.
</item 160>

<item 161>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
As for call quality, these were good enough. I called a friend during an hour-long walk, and she was able to hear me despite beeping trucks and wind. In her
words, I sounded “echo-y,” and she could hear a lot of the ambient noise around me, but at no point was she unable to hear me. I do like that you can pair the
glasses to multiple devices and have them switch between the two — that’s something the Ray-Ban Meta Smart Glasses weren’t really capable of. However, this is
only useful if you’re getting clear glasses, as you shouldn’t be wearing sunglasses indoors while on your laptop.

The right side has two action buttons. The volume rocker is on the left side. You can also see some of the directional speakers and mics.

The controls are at least easy to navigate. On the left arm, you’ve got a self-explanatory volume rocker. (Though, I found myself reaching for the volume rocker
on my phone far more often.
</item 161>

<item 162>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
That’s not bad considering Google’s first-gen smartwatch retailed for $349.99 when it first launched a little over a year ago.

The first-gen Pixel Watch may not be as capable as the new Google Pixel Watch 2, but they have a number of strengths in common. Both offer health and
fitness-tracking features powered by Fitbit, allowing you to enjoy special features like FDA-cleared EKGs. The wearables also support Google services like
Google Assistant and Google Wallet. And now, thanks to the new Wear OS 4 update, you get access to the Google Calendar app, Gmail, and the new Safety Check
feature introduced with the new wearable.

There are some trade-offs, though. The Pixel Watch 2 offers superior battery life, whereas the last-gen model struggles to last a full day. The newer wearable
also sports some new tricks, including Sleep Profiles, abnormal heart rate tracking, and nightly SpO2 features.
</item 162>

<item 163>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—M. Mahardy

Related The Resident Evil 4 remake pulls off the same great trick

Top 10

10. Armored Core 6: Fires of Rubicon

Developer: FromSoftware

Where to play: PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

Nothing else feels like Armored Core.

The giant robot you pilot heaves with the weight of a six-story building but flies into the sky as nimble as a hummingbird. You can skate along the ground,
rocket into the air, and change directions in the blink of an eye. You are agile, resilient, deadly.

With your hands tightly gripping the controller, you can unload four different weapons at once, weapons you’ve picked out of an armory that could rival a small
nation. You target, aim, and fire while moving faster than a fighter jet, dodging streams of missiles, arcs of gunfire, bazookas, and flames.
</item 163>

<item 164>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
So an age-old hero in a green tunic has to step in. We all know the beats — how could you possibly make that into anything new?

Tears of the Kingdom definitely didn’t seem like it was poised to make that happen: a sequel to one of the most popular Zelda games ever made, originally
conceived as DLC, and built on the same map. Yet, it is something else entirely. It’s not just that Breath of the Wild was a rough draft for Tears of the
Kingdom — it’s that the entire Zelda series was a collection of stepping stones that led in winding, influential pathways to this wacky, wonderful, and
thoroughly new world of Hyrule.

I mean, Ultrahand alone. Just absolutely slathering pieces of wood in what amounts to magical Gorilla Glue and watching in wonder as the game’s physics engine
roars to life in response.
</item 164>

<item 165>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
I also like that it supports the latest high dynamic range codecs, so you'll get the brightest, most vibrant colors possible.

If you need a super large screen and you don't have a ton of cash lying around, this option from TCL is solid. It has support for the latest high dynamic range
codecs like Dolby Vision for great colors, and the built-in Fire TV interface features essentially any app you want. It's not the brightest or prettiest TV
ever, but it is big and has bold color.

Nanoleaf's 4D Kit (9/10, WIRED Recommends) can turn any movie or video game into a beautiful, immersive experience. The kit comes with both a trimmable light
strip that fits TVs as large as 65 inches, and Nanoleaf's 4D camera that captures the TV screen's colors and projects them onto the wall behind the TV. The
larger size is on sale, too, if your TV is between 65 and 85 inches.
</item 165>

<item 166>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$400 at Amazon (refurbished)

Jsaux Mod Case for Steam Deck $ 24 $ 30 20 % off $ 24 $ 24 $ 30 20 % off A protective modular case system for Valve’s Steam Deck. It consists of a base case
with grippy texture, a built-in kickstand, a removable lid, and a rear mounting system that can attach a power bank using an adjustable strap or Jsaux’s add-on
cooling fan. $24 at Amazon

Jsaux’s 45W USB-C charger with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a
Nintendo Switch or just about any USB-C phone or tablet. It’s just $15.19 ($3 off) right now at Amazon.

with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a Nintendo Switch or just about
any USB-C phone or tablet.
</item 166>

<item 167>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
It’s a mechanic that feels inspired by recent roguelikes, such as Hades, and it does a great job of adding customizability and replayability.

Have you ever thought about what it would be like to hear Piranha Plants serenade you? Screenshot by Sam Rutherford/Engadget

However, the biggest twist in the game is the Wonder Flowers themselves. In addition to the one Bowser stole, there’s also one hidden in almost every stage. And
if you find it, you better be prepared for the unexpected. Touching them transports you to an alternate dimension where the rules of the Marioverse have been
completely rewritten. In one level Super Stars rain down from the sky, while in another you might be transformed into a giant slime. You may also run into
Wonder Flowers which converts the game from a side scroller into a top-down 2D maze or suddenly find yourself the target in a shooting gallery.

Almost every flower is different and the possibilities are seemingly endless.
</item 167>

<item 168>
Teenage Engineering's K.O. II sampler proves the company can do cost-friendly cool (Engadget, 2023-12-19T15:00:38+00:00)
Before our review unit even showed up, several users were complaining that theirs had defective faders. Enough folks were having this problem that it quickly
became known as “fadergate.” One brave creator even took their unit apart and, possibly, discovered the cause — the internal pins were bent and not making a
connection. I asked Teenage Engineering about the issue and will update this story once I hear back.

Some buyer’s theorized that the issue might be caused by the fact that the K.O. II ships without the caps on its rotaries and fader. They come loose in the box
to enable the packaging to be flatter, but the cap for the fader is unusually tight fitting. This led to speculation that the enthusiasm required to push this
cap down might be putting too much pressure on components inside, opening up the cruel possibility of users breaking their own devices before they even got to
play with them.
</item 168>

<item 169>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And if you just enjoy a good yarn and have access to basically any screen and $15, then you’re a perfect mark too. It runs as well on console and PC as it does
on iOS and Android, so don’t fret about where you play, just do so and soon! Before Square Enix stops investing in all these oddities. —Chris Plante

22. Marvel’s Midnight Suns

Developer: Firaxis Games

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

[Ed. note: Marvel’s Midnight Suns was released in 2022, but it just barely missed the cutoff for our best video games of 2022 list, so it’s eligible for our
2023 awards.]

I know what you’re thinking: Another licensed Marvel game? Come on, right? But hear me out. I played Marvel’s Avengers, too, and this isn’t that.
</item 169>

<item 170>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Valve Valve Steam Deck OLED SCORE 89 Engadget 89 Critics - Not yet scored N/A Users - Not yet scored N/A Pros Improved battery life

Bright and smooth visuals

Better thermals

Feels less top-heavy

Long charging cable Cons Still ridiculously large

Seriously it’s so big

Valve Valve Steam Deck OLED This isn't the Steam Deck 2 some are waiting for, it's just a welcome improvement on an already good device. $549 at Steam

OLED screen

The HDR OLED display looks fantastic. It features a wider P3 color gamut, pure blacks and a peak brightness of 1,000 nits, compared with the original max of 400
nits. In action, this means the screen’s bezels meld with the black of any game, creating a more polished frame for retro aspect ratios and providing room for
higher-contrast colors. The screen on the new model doesn’t support variable refresh rates (VRR), but it now tops out at 90Hz, while the original could only hit
60Hz.
</item 170>

<item 171>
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
</item 171>

<item 172>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
When we award the Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth
fitting into your schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .

It appears, at first glance, that Valve cribbed from Nintendo’s playbook with the Switch OLED, for which Nintendo upgraded the device’s screen but not its guts.
In terms of raw power, the Steam Deck OLED is identical to the original Steam Deck. Valve says this synchronicity is meant in part to continue to provide
developers with a single goal when optimizing their games — though it promises that the Steam Deck 2 (which the company hopes to release in two to three years)
will have a generational power leap.

For those who haven’t tried a Steam Deck, though, I wouldn’t wait for its sequel. Because while Valve hasn’t upped the horsepower, it has improved practically
everything else.
</item 172>

<item 173>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
Manufacturers typically use die-shrinks to either improve performance or efficiency, and Valve has chosen the latter. The max frequency of both the GPU and CPU
are identical between the LCD and OLED models, so for developers tuning their games for Steam Decks, they only have a single performance target.

In concert with the more-efficient processor, there’s also a 25 percent larger battery with a 50Whr capacity, compared to the original’s 40Whr. According to
Valve, these changes combined result in a 30-50 percent increase in longevity between the two generations — the official battery life claim is "three to 12
hours." In our review, we measured a playtime increase of 62 percent when playing Hades on the OLED model versus our 18-month-old original. (Batteries degrade
over time, which explains why our gains were more pronounced.)

The new internals make the Steam Deck OLED marginally lighter, and also cooler to the touch when playing games, aided by a slightly larger fan.
</item 173>

<item 174>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $119.99 Amazon Best Buy

8BitDo SN30 Pro (Special Edition) The 8BitDo SN30 is more than a small controller best suited for tiny hands. It also oozes nostalgic vibes to make you feel a
bit of what mom and dad did while playing the original SNES — albeit, with modern games on PC or the Nintendo Switch. What’s more, its see-through color schemes
are sure to entice just about everyone, regardless of what year you were born.

Price: $44.99+ Amazon Walmart 8BitDo

Nintendo Switch Lite (Isabelle’s Aloha Edition) The Steam Deck may have ushered in a new era of handheld gaming, but it’s a bit pricey and overbearing for a
child. That said, there’s still no substitute for the simplicity of Nintendo’s Switch Lite and its travel-friendly 5.5-inch display.
</item 174>

<item 175>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
First, Epic announced it was bypassing Apple and Google’s app store fees. It deployed a hotfix update to Fortnite without either company’s knowledge, letting
you purchase V-Bucks directly through its own payment processing option at a discount. Apple and Google almost immediately reacted by kicking Fortnite off their
app stores for breaking the rules.

Then: surprise! Epic was ready and waiting with two lawsuits and an attack ad, depicting a Fortnite hero throwing a unicorn-llama hammer into a giant screen
reminiscent of Apple’s famous “1984” Macintosh ad.

It was a striking publicity blitz followed by a lot of slow-moving court proceedings. While the Apple lawsuit went to court in 2021, the Google one was delayed
again and again. A ruling came down for the Apple trial that September, and it was mostly decided in Apple’s favor, though both parties are waiting for the
Supreme Court to potentially weigh in. Meanwhile, the machinations for its fight against Google continued, and now…

It is time for trial number two.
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
</item 177>

<item 178>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
But is that distinction really enough to make a difference?

The double tap algorithm has to be able to sort through a lot of noisy data to detect when you are — and aren’t — making the gesture. GIF by Amelia Holowaty
Krales / The Verge

Yes, according to David Clark, senior director of Apple Watch software engineering. “Because we’re on a purpose-built part of the processor, we’re not
contending with all the other things the CPU is doing at any given time,” says Clark. The result is the Series 9 and Ultra 2 are 15 percent more accurate at
detecting the double tap gesture, and the feature itself is much less power intensive.

I wouldn’t blame anyone for feeling skeptical. But there is an absurd amount of data that needs to be processed for double tap to work. At the most basic level,
the algorithm that detects the double tap gesture is trained on data from the accelerometer, gyroscope, and optical heart rate sensor collected from the wrist.
</item 178>

<item 179>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The best games this year told their stories in interesting ways, be it ignoring your superpowers to bike through your old neighborhood in Queens, a musical
number, or fractured memories hidden in a puddle. But Baldur’s Gate 3 takes experimental storytelling to another level. Every choice and every new direction is
a simple success, fail, or crit away. One roll of the dice after another can take you all the way from a crashed Nautiloid to the city of Baldur’s Gate itself.

In a year filled with beautiful stories and powerful moments, it’s the spinning whir of Baldur’s Gate 3’s d20 that defined video game storytelling in 2023. —RG

1. The Legend of Zelda: Tears of the Kingdom

Developer: Nintendo EPD

Where to play: Nintendo Switch

Princess Zelda is missing. Ganondorf has returned, somehow, and he’s really hot. So an age-old hero in a green tunic has to step in.
</item 179>

<item 180>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
Other improvements include support for both Wi-Fi 6E and Bluetooth 5.3, together with a new antenna array that will give a better experience when using both at
the same time. There’s also a reworked power supply (it has a logo now!) with a longer 2.5m cable that will charge the OLED model from 20 to 80 percent in “as
little as 45 minutes.” The thumbsticks have also been made 1mm taller, and the touch pads' haptics are slightly sharper.

Valve

The Steam Deck OLED starts at $549, and will replace all but the entry-level model in the range.
</item 180>

<item 181>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
In fact, it shouldn’t go unremarked upon that the arrival of the new 14-inch signaled the merciful end to that particular technology, as the last Touch Bar Mac
— the 13-inch Pro — was replaced by the new 14-inch model.

Design

I would say, more than anything, the thing I miss moving from the MacBook Pro to the Air is the ports. True story: At last year’s CES, I had to locate an Apple
Store in the Venetian because my external SD reader failed (I won’t say which TechCrunch staff member laughed at me in that predicament, but they know who they
are). I understand that an SD reader is kind of a niche need in these days of everyone shooting everything on their, so I can at least understand Apple’s
justification for keeping it to the Pro system (the new iMac doesn’t have one, either).

Ports are a different story. More ports is better. It’s simple math. People can’t get enough of the things.
</item 181>

<item 182>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
If you want to jump in head-first with Proton services, the company has discounted Proton Unlimited, which includes access to VPN, Mail, Calendar, Drive and
Pass, to just under $9 per month for the first year.

LG A2 OLED TV

We expect to see many more TV deals as we get closer to Black Friday, but for now one standout is LG's 48-inch A2 OLED TV on sale for a new low of $550 at Best
Buy. This is an entry-level model from 2022, so it's limited to a 60Hz refresh rate, lacks HDMI 2.1 ports and doesn't support other gaming-friendly features
like VRR. That said, it's still an OLED TV, so it delivers deep contrast, bold colors, wide viewing angles and low input lag. At this price, it should be a nice
step-up option for smaller or secondary rooms. Just note that it can't get as bright as higher-end OLED sets, so it's best situated away from direct sunlight.
</item 182>

<item 183>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
Sony DualSense controller

There’s another slice of our staff who swear by Sony’s DualSense, a modern controller that retains the symmetrical analog stick arrangement that PlayStation
controllers are known for. Compared directly to the Xbox controller, the DualSense has similar levels of compatibility (both are compatible with Android and
iOS, and feature built-in Bluetooth for support on PC). However, the DualSense does have key differences, as well as a few perks that help to justify its higher
$69.99 price.

In terms of using the DualSense on a PC, it’s possible to do, but it’s a little complicated. It can connect via Bluetooth for a wireless connection, but games
that don’t support the DirectInput controller API likely won’t recognize it as a controller. Plugging the controller into your PC might solve that issue, but
there are other ways to get around this barrier if playing wirelessly is important to you.

One is to rely on Steam, which supports the DualSense controller with its SteamInput API.
</item 183>

<item 184>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
The chip behind double tap

Double tap technically isn’t a new gesture so much. In 2021, Apple introduced Assistive Touch, an accessibility feature designed for people with limb
differences or mobility issues. The idea was to give these folks a way to navigate through menus and control the Apple Watch without needing a second hand.

On the surface, it can seem like double tap is a rebadged version of Assistive Touch. That’s led to understandable confusion as to how the two features differ —
and why double tap isn’t available on older Apple Watches that support Assistive Touch (Series 4 or later, including the first-gen SE and Ultra).

The short answer is that the Apple Watch Series 9 and Ultra 2 have a more powerful chip. Specifically, the new S9 features four neural engines for machine
learning, which is what powers double tap. On older watches, Assistive Touch was run on the main CPU. But is that distinction really enough to make a
difference?
</item 184>

<item 185>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Battery-boosting software tech: Tim covers Breathe Battery Technologies, a startup that’s developed a bit of software that can be slipped into just about any
lithium-ion battery in use today — endowing it with either faster charging speeds or greater longevity.

What lies beyond ChatGPT: Anna surveyed 10 investors about the future of AI and what they believe might be the next big thing. Among other topics, they touched
on where startups still stand a chance, where oligopoly dynamics and first-mover advantages are shaping up and the value of proprietary data.
</item 185>

<item 186>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The Steam Deck OLED now includes a Wi-Fi 6E radio (great if you have a modern router and connection to make use of it) and a dedicated Bluetooth module, which
allows for improved audio quality with wireless headphones, the option to wake the Steam Deck from a controller, and the capability to connect many Bluetooth
controllers for multiplayer. The haptics are noticeably improved, with a wider frequency range. And the touchscreen is markedly better — it’s responsive to the
point where I don’t feel the need to plug in a USB-C keyboard anytime I need to type a few words.

A review for spec specifics If you’re the sort of person who likes the nitty-gritty technical details of screens and batteries, we also recommend reading The
Verge’s review.

Valve also claims that the Steam Deck OLED is more repairable, which, mercifully, I didn’t have the need to test for myself. (Parts will once again be sold
through iFixit.)
</item 186>

<item 187>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
Update (Nov. 17): Checked prices and links for accuracy.
</item 187>

<item 188>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
The updated display is smooth, crisp and bright, like a perfect lemon tart. (Even then, I do not recommend licking the screen.)

Battery life

One of the downsides of the first Steam Deck was its short battery life, which maxed out at eight hours, and that was only under ideal conditions. Valve says
the new Steam Deck battery will last 30 to 50 percent longer, depending on how you’re playing, and it charges faster — the company claims it will go from 20
percent to 80 percent in 45 minutes.

Custom AMD APU

The Steam Deck OLED has a die-shrunk version of the custom AMD APU found in the original Steam Deck — same CPU and GPU, just more efficient. This is the process
Sony takes advantage of to build the PS4 Slim and PS5 Slim, but instead of collapsing the Steam Deck around smaller hardware, Valve chose to add a bigger
battery and larger fan to its existing chassis.
</item 188>

<item 189>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
The original Steam Deck had a 7-inch 800p LCD running at 60Hz. The new model squeezes a 7.4-inch OLED screen into the same space, significantly shrinking the
bezels around the display. The new panel runs at the same resolution, but with a refresh rate of up to 90Hz. It’s also HDR, covering 110 percent of the P3 color
space with a peak brightness of 1,000 nits — the old model maxed out at around 400 nits. Like all OLED screens, it has pure blacks and near-instantaneous
response times. As before, anti-glare etched glass is available, but only on the premium model.

The Steam Deck OLED has a die-shrunk version of the same custom APU found in the original Steam Deck. The new APU is produced on a 6nm process, rather than the
older 7nm process.
</item 189>

<item 190>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
These days, Steam generally peaks at over 30 million, with valleys of 20 million. Fortnite’s valleys are closer to 3.8 million.]

Tim Sweeney says he plays Jellie in Fortnite. Image: Epic Games

Okay, let’s do a lightning round. What’s your favorite Fortnite skin?

I play as Jellie! Jellyfish. You know, the big tentacles? It’s just so cool!

Will Epic ever announce Unreal Tournament 3 X?

Forever in motion, the future is.

Why is Fortnite still not playable on Steam Deck?

If we only had a few more programmers. It’s the Linux problem. I love the Steam Deck hardware. Valve has done an amazing job there; I wish they would get to
tens of millions of users, at which point it would actually make sense to support it.
</item 190>

<item 191>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
Yes. But you might find that the screen and the battery justify the double dip. For someone like me, who puts hundreds of hours into the Steam Deck each year,
the upgrade is inescapable.

And if you don’t have a Steam Deck? How many times can I say it: This is my favorite console ever. And it just got better.

The Steam Deck OLED will be available Nov. 16 to purchase through the Steam storefront. The hardware was reviewed with a unit provided by Valve. Vox Media has
affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via affiliate links. You can find
additional information about Polygon’s ethics policy here .
</item 191>

<item 192>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$893 at Amazon

Sony InZone H3 $ 58 $ 100 42 % off $ 58 $ 58 $ 100 42 % off The InZone H3 is the wired (3.5mm / USB-A) model in Sony’s latest lineup of gaming headsets, which
are compatible with both PlayStation and PC. You can customize the audio profile of InZone headsets with the InZone companion app and Sony’s Spatial Sound
Personalizer. $58 at Amazon$60 at Best Buy

Elgato Stream Deck Mini $ 59 $ 80 26 % off $ 59 $ 59 $ 80 26 % off Elgato’s Stream Deck Mini is a smaller, six-key version of its popular macro pads. Its LCD
keys can be customized to offer quick one-button macros during a livestream, or it can simply control shortcuts on your computer and connect to your smart home.
</item 192>

<item 193>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
Back in April 2021, the company finally started bumping its webcams from 720p to 1080p. It was a long-awaited refresh for a company that puts so much emphasis
on its mobile imaging. The new hardware was coupled with improvements brought on by the M1’s on-board digital signal processing. While the camera hardware has
remained the same since, updates to the chips have further tweaked picture quality. As it stands now, the webcam is totally fine, and the addition of portrait
and studio lighting modes further improve its. Portrait mode does still have some trouble with edges. I wear over-ear headphones while podcasting, and it hasn’t
quit figured out what to do with the gap between the band and my head.

Frankly, however, Apple’s biggest enemy here is itself. Continuity Camera is a game changer for many. The system lets a mounted iPhone take over webcam duties,
and there’s really no comparing the two. I never go on a trip without the Belkin MagSafe camera mount.
</item 193>

<item 194>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
Because while Valve hasn’t upped the horsepower, it has improved practically everything else. The Steam Deck OLED has longer battery life, faster Wi-Fi, and a
stand-alone Bluetooth module. And the screen isn’t just OLED; it’s HDR OLED — the first HDR OLED screen on any gaming portable, with a peak brightness of 1,000
nits for HDR content and 600 nits for SDR (for comparison, the original screen’s peak brightness was 400 nits). And somehow, with all of these additions, the
Steam Deck OLED is lighter.

So, goodbye, old Steam Deck; hello, new Steam Deck.

The Steam Deck OLED delivers on Valve’s original promise

OLED is in the name for a reason.

The OLED panel in the new Steam Deck is lighter, thinner, and more power efficient than its LCD predecessor. It’s also bigger and faster. Though the device has
the same shape as the original Steam Deck, smaller screen bezels allow for a display that’s slightly larger, at 7.4 inches compared to 7 inches.
</item 194>

<item 195>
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
</item 195>

<item 196>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Engadget

Even with improvements to the battery, thermals and weight distribution, the Steam Deck OLED is still more of a Wii U than a Vita. It’s a beast of a handheld,
and it makes the most sense as a portable console to use around the house, rather than a truly travel-ready device. The new model even comes with an extra-long,
2.5m charging cable, designed specifically with couch-based players in mind. I didn’t test out the docking station with the new Steam Deck, but Valve recently
released a SteamOS update that lets players take advantage of HDR and VRR on external displays, which only drives home the Wii U-ness of it all.

As far as software, you know the drill by now. Valve has rolled out labels for Steam games signifying how well they’ll work on the handheld, with four levels:
unknown, unsupported, playable and verified. Playable games generally come with a small caveat, like having to deploy the on-screen keyboard, while verified
games have been fully optimized for portable play.
</item 196>

<item 197>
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
</item 197>

<item 198>
Twitch’s money guy talks about the revenue split controversy and its monetization long game (TechCrunch, 2023-10-26T22:28:10+00:00)
I have to wonder if those decisions to change these policies were in response to competition from other platforms.

I would say it this way: I think they are an acknowledgement, and maybe a closer connectivity to the community via Dan specifically. I credit Dan in his short
time as CEO to really make some big, hard decisions. Both the launch of Partner Plus, as well as simulcasting, the embed stuff we talked about in the keynote —
these are three things that I think are very much an acknowledgement of the feedback from the community. We’ve made that change, so I wouldn’t call it out of
competitive pressures. I would call it out of focus on the community.
</item 198>

<item 199>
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
</item 199>

<item 200>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
As you collect orbs, you thread together puzzles that will have you weaving in and out of realms in a truly mind-bending experience.

Created by Geometric Interactive, a studio founded by developers who previously worked on Limbo and Inside, Cocoon’s brain teasers unfold in a dark sci-fi
world. The game goes light on a story that combines biological and mechanical philosophies alike. As you make your way through, you’ll hear the hum of engines
and the moist squishy sounds of unknown creatures’ moving flesh.

Cocoon has one-off puzzles that are downright brilliant, but what makes it truly great is the sum of its parts. The pacing of each section feeds smoothly from
one challenge to the next. Like the best puzzle games, Cocoon presents instances where an earlier brain teaser might serve as an unsaid tutorial that teaches
you a step for a later, more complicated puzzle. Cocoon presents challenges, but it’s also just a joy to play. It is one of the most memorable puzzle games I’ve
ever played.
</item 200>
=== END ITEM id=b81d581a7ef73775 ===
