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

=== ITEM id=04d572abb2892fbf ===
Gold sentences and facts:
Sentence 0: But by the age of 16, she is public property – incapable of going outside without being mobbed, and her love of singing and dancing now a lucrative resource.
  Fact 0.0: By the age of 16, the person described is public property.
  Fact 0.1: By the age of 16, the person described is incapable of going outside without being mobbed.
  Fact 0.2: By the age of 16, the person described's love of singing and dancing is now a lucrative resource.
Sentence 1: "It was almost like this very strange, subtle clue to the media that they don't know everything that happened in that relationship, and I can have something really major and traumatic happen to me and they don't know about it," she told NPR.
  Fact 1.0: The speaker described it as almost a very strange, subtle clue to the media.
  Fact 1.1: The clue signals that the media does not know everything that happened in that relationship.
  Fact 1.2: The speaker says something really major and traumatic could have happened to her that the media does not know about.
  Fact 1.3: The speaker told NPR this.

Retrieved items:
<item 1>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
Meta’s position that apps are somehow different, then, is a fairly extreme position to take.

“Instead of designing its products with kids’ safety and privacy in mind, Meta would rather push blame onto parents and other companies to obscure the damage
they’ve already done to young people,” said Sacha Haworth, executive director of the Tech Oversight Project, a nonprofit devoted to reigning in Big Tech, in
reaction to the news. “No one disputes that Google and Apple need to do more to protect children on their platforms, apps and devices. That fact does not
absolve Mark Zuckerberg or Meta for years of willful negligence, and this announcement shows that the company’s outright hostility toward protecting kids is
sewn into the fabric of its profit model.”

Apple and Google did not return requests for comment.

Updated, 11/15/23, 4:40 PM ET, with comment from Tech Oversight Project.
</item 1>

<item 2>
Fans spot Travis Kelce wearing Taylor Swift-themed friendship bracelet before she attended his game (The Independent - Life and Style,
2023-09-26T22:05:34+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Fans have spotted Travis Kelce wearing a friendship bracelet with Taylor Swift lyrics on it, just days before she attended his Kansas City Chiefs game.

In a video posted to TikTok on 25 September, a fan shared a photo of Kelce posing with the piece of jewellery on his wrist. The post came after Swift was seen
enthusiastically cheering him on in the box seats at Arrowhead Stadium, fuelling speculation that she and the athlete are dating.
</item 2>

<item 3>
Looking for a book to read? Here are 14 tips for October (The Sydney Morning Herald, 2023-10-01T21:04:20+00:00)
No doubt the updated edition will have the verdict on SBF. The Woman in Me

Britney Spears, Simon & Schuster, $49.99. October 25 The huge-selling American singer has negotiated the slings and arrows of outrageous fortune in her 41
years, but at the heart of this book – said to have earned her a $US15 million ($23.3 million) advance – is the controversial “conservatorship” by which her
father and others were given almost complete control of her life, but still failed to stop it going off the rails many times.

Sure to be a bestseller, the book is described as a candid account of her life – exactly what her fans want. Mr Einstein’s Secretary

Matthew Reilly, Macmillan, $44.99. October 17 Hannah Fischer lived her early life in Berlin, and her next door neighbour was Albert Einstein – he seems to be
having a popular culture moment. She idolised him, and she loved physics.
</item 3>

<item 4>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
“I think some people think that they saw our first date at that game? We would never be psychotic enough to hard launch a first date,” Swift joked.

Back in April, it was revealed that Swift and British actor Joe Alwyn had broken up after six years of dating. The former couple were notoriously private, as
the Conversations with Friends star previously expressed he didn’t want to discuss their relationship because it “feeds into a weird part of the culture”.

Now, Swift has shared that she has nothing to hide in her new relationship with Kelce. “When you say a relationship is public, that means I’m going to see him
do what he loves, we’re showing up for each other, other people are there and we don’t care,” she said. “The opposite of that is you have to go to an extreme
amount of effort to make sure no one knows that you’re seeing someone. And we’re just proud of each other.”
</item 4>

<item 5>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
"A farewell to twang," the New York Times called it.

Taylor knew change was necessary. "I don't have the option of making music that sounds just like what I've done before," she told Popcrush. "People will see
right through it. They'll see that I was lazy".

Her label begged her to add three country-leaning songs to the album, but she stood her ground.

"At a certain point, if you chase two rabbits, you lose them both."

Welcome To New York itself is the sound of creative and personal freedom. Taylor moved to the city in 2014 and was amazed to discover she could go grocery
shopping largely incognito.

"My friends and people who know me have commented that I'm physically different since being here," she told NYC radio station WKTU. "That song is about the
endless hopefulness and endless possibilities that New York seems to present," she added in an interview with Access Hollywood.

All proceeds from the track are donated to New York City's Public Schools.
</item 5>

<item 6>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
Elsewhere in the conversation with Time, the “Anti-Hero” singer said that she tries not to let the paparazzi get to her, even though so many of her outings with
pals go on to make headlines. “Over the years, I’ve learned I don’t have the time or bandwidth to get pressed about things that don’t matter. Yes, if I go out
to dinner, there’s going to be a whole chaotic situation outside the restaurant. But I still want to go to dinner with my friends,” she said.

She emphasised how her perspective about the media has changed over the years, adding: “Life is short. Have adventures. Me locking myself away in my house for a
lot of years - I’ll never get that time back. I’m more trusting now than I was six years ago.”

With his love life in the public eye, Kelce has also opened up about his relationship with Swift.
</item 6>

<item 7>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
“Whether he realises it or not, Mr Federline has not only violated the privacy and dignity of the mother of his children, he has undermined his own children,
whose privacy he should protect,” the statement read. “Putting aside his ITV interview, Mr Federline’s ill-advised decision to post an old video of his 11 and
12-year-old children was cruel, bottom of the barrel stuff. It was abhorrent.”

“In addition to demeaning himself and violating societal norms, he has now also created various legal issues for himself, including, but not limited to,
implicating cyber-harassment and cyber-bullying statutes, among other things.”

The Woman in Me hits shelves in the US and UK on 24 October.
</item 7>

<item 8>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
So there’s no specific technology that’s been favoured in this proposal,” she also told the committee, adding: “So many technologies are being developed all the
time — while we are speaking — and they will continue to develop. So I think it’s important that the legislation has to be technology neutral.”

Earlier this week a seminar organized by the European Data Protection Supervisor (EDPS), an advisory body to the Commission on data protection law, heard from
more than 20 speakers across civil society, academia and industry expressing deep misgivings about the Commission’s approach — including a warning from the EDPS
himself that the EU could be at a tipping point for freedom and democracy if it does not turn back from the plan to do non-targeted scanning of private
messages.

Johansson had been invited to participate in the seminar but declined to attend. She didn’t offer a direct response to the EDPS’ concerns today but she did
counter a number of arguments heard at the session earlier in the week — including refuting the suggestion that her proposal amounts to mass surveillance.
</item 8>

<item 9>
Young Taylor Swift fans go viral for struggling to open the star's CD: 'Making me laugh' (FOX News - Lifestyle, 2023-11-11T10:00:36+00:00)
Lilly shared with Fox News Digital.

MOM GOES VIRAL ON TIKTOK AS 10-YEAR-OLD DAUGHTER STRUGGLES TO OPEN CD: 'I'M OFFICIALLY OLD'

"Going to her concert was amazing, but having her notice our video is something I still can’t wrap my head around."

Annika said she never imagined that millions of people would have found the video so comical, let alone the "1989" singer herself.

"Who would have thought that getting a CD while sporting a broken wrist would lead to something so huge?" Annika said.

"I figured maybe a few people would see our video, but then, bam —Taylor Swift saw it. She actually saw me and liked it. It’s crazy."
</item 9>

<item 10>
Fans spot Travis Kelce wearing Taylor Swift-themed friendship bracelet before she attended his game (The Independent - Life and Style,
2023-09-26T22:05:34+00:00)
After the game, which saw the Chiefs beat the Chicago Bears 41-10, Kelce was seen leaving the stadium in a blue and white splatter-paint denim suit. Eagle-eyed
fans were quick to believe that Kelce’s outfit paid homage to Swift’s forthcoming album, 1989 (Taylor’s Version), which is due for re-release on 27 October.

After the two escaped the crowd at Arrowhead Stadium in Kelce’s convertible, according to photos and videos posted online, the football star reportedly rented
out Prime Social Rooftop in Kansas City for a post-game celebration with his family, his teammates, and Swift.

“Travis bought out the restaurant for his family and team. Taylor arrived, wearing a denim dress, and was seen snacking, having some cocktails and dancing
alongside Travis,” the witness told Entertainment Tonight. “The two were very affectionate with one another but kept things fun and lighthearted.
</item 10>

<item 11>
Subtle as a sledgehammer, a pop icon returns (The Age, 2023-11-30T18:30:00+00:00)
But its sassy sentiment – “I would want myself”, particularly suited to clips of youthful coming-of-age expression – clearly caught on with the TikTok crowd,
which is how pop stardom happens these days. In another popstar move, McRae also channelled an alter ego (Tatiana, who’s “ballsy, loud and obnoxious”) for
Greedy’s vibrant music video, a fun throwback to choreographed Y2K-era aesthetics – McRae dancing all lustily on a Zamboni (so Canadian) – which surely helped.

In this context comes Think Later, McRae’s sophomore release. Almost completely produced and co-written with Ryan Tedder (OneRepublic), it sports his hit-making
trademarks, for better or worse – pristine songcraft hooked around off-kilter concepts that can’t help but catch the ear, but punishingly midtempo, songs
searching for gravitas over, say, fun.
</item 11>

<item 12>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
In conversation with his brother Jason, 35, the two addressed concerns from longtime football enthusiasts who were frustrated by the constant Swift references
throughout Sunday’s game at MetLife Stadium.

Not only did the football league promote last Sunday’s game by speculating whether the Grammy winner will attend the Chiefs-Jets match, but cameras were
constantly panning to the star-studded suite. During the game, Swift was joined an A-list group of guests, including her best friends Blake Lively and Ryan
Reynolds, Game of Thrones star Sophie Turner, and actor Hugh Jackman.

The NFL also introduced a special segment with Carson Daly and The Voice, where the famed host attempted to explain the specifics of football to “Swifties.”

In the New Heights podcase episode, titled “The NFL Needs to Calm Down”, Jason asked his brother plainly whether he thought the football was “overdoing it” with
the coverage of Swift during the game.

“I think everybody is just, like, overwhelmed,” the Chiefs tight end replied.
</item 12>

<item 13>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
As the restrictions get tighter, Britney acts out – and ends up legally denied her freedom for 13 years, under a conservatorship controlled by her father.

Her body felt like public property

From day one, Britney’s body is made fair game. Between the videos for her debut single, Baby, One More Time and Sometimes, the media noted her changing
physique and concluded that the 16-year-old must have had breast implants – rather than simply going through puberty. She notices that talkshow hosts ask her
about her chest, while her boyfriend Justin Timberlake gets asked serious questions about his music. It’s one of many pressures that ultimately push her to
breaking point, and when she writes about shaving her head in a salon in 2007, she frames it as a “fuck you” to the impossible beauty standards she felt forced
to live up to: “I’d smiled politely while TV show hosts leered at my breasts, while American parents said I was destroying their children by wearing a crop
top.”
</item 13>

<item 14>
Travis Kelce faces backlash after comments about ‘finding a breeder’ resurface amid Taylor Swift romance (The Independent - Life and Style,
2023-10-30T20:56:51+00:00)
“Forever grateful that Joe Alwyn kept to himself and is private,” one wrote, referring to Swift’s ex-boyfriend of six years.“It’s what makes Travis Kelce’s
statements from earlier this year about ‘finding a breeder’ cringe. You are free to say what you want but are not free from the consequences of doing so. Women
are not objects.”

“‘Start breeding,’ oh this is just f***ing disgusting and it’s setting us back so much,” another added. “Women aren’t baby-making machines, women are more than
the man they’re dating, we are more than marriage.”

“Ain’t a Swiftie but don’t have to be one to be weirded out about Travis Kelce calling women ‘breeders,’” someone else wrote. “That ain’t it dude.”

Many other people went on to criticise claims about Swift and Travis having children soon, since the singer is about to return to her Eras Tour until November
2024.
</item 14>

<item 15>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
And we’re just proud of each other.”

Speaking to Time, Swift detailed exactly how much work went into preparing for her Eras Tour - where each concert spans over 180 minutes, with more than 40
songs from at least nine albums and 16 costume changes. “Every day I would run on the treadmill, singing the entire set list out loud,” she told the outlet.
“Fast for fast songs, and a jog or a fast walk for slow songs.”

She also stopped drinking and underwent three months of dance training, something that she admitted is “not my strong suit”. After she plays a run of shows,
Swift said she takes a day to rest and recover before taking the stage once again. “I do not leave my bed except to get food and take it back to my bed and eat
it there,” she revealed. “It’s a dream scenario.”

Most recently, a heat wave in Brazil forced Swift to postpone the second night of her Eras Tour shows in Rio de Janeiro.
</item 15>

<item 16>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
24: Swift mingles with Donna Kelce



"Talkin' over a football team." - Mean

Swift already seems to be making friends with the family. Swift was sitting next to Donna in the box and the two were seen talking and laughing as the game went
along.

Sept. 24: Postgame interviews turn into Swiftie talk

The postgame press conference seemed more about Swift and Kelce than it did about the actual game. The media wanted any insight it could get into the
relationship and how Swift ended up at Arrowhead.

"He told me at the last minute," Mahomes said when asked if he knew Swift was coming. "There's some things with Trav where he kind of just says it and you don't
know if it's true or not. He says it so calmly. ... Friday he was like, 'Yeah, I think she's coming to the game this weekend,' and then moved about his
business."
</item 16>

<item 17>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
“So only those that really cannot deal with the problem with mitigating measures… and only after a court decision and only during a specific period they will be
allowed to do the detection,” she went on. “We will also limit the reporting so that we will also receive fewer but hopefully better reports.”

Johansson’s arguments to MEPs that her proposal does not overreach also lent on the existence of other EU laws — such as the bloc’s data protection framework —
which she suggested will act as balancing checks on the scope of possible CSAM-scanning. “It’s also important that we continue to comply with all relevant
legislation. For example the GDPR and other requirements, there are no derogation from that in my proposal,” she said.

“It’s also important — and I know that’s been part of the debate — that it should not be a slippery slope,” she added. “The proposal specifically prohibits
using the detection technologies for any other purpose than the detection of child sexual abuse online — and only with verified indicators of child sexual abuse
provided by the EU Centre.”
</item 17>

<item 18>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
“This is the proudest and happiest I’ve ever felt, and the most creatively fulfilled and free I’ve ever been,” Swift told Time. “Ultimately, we can convolute it
all we want, or try to overcomplicate it, but there’s only one question... Are you not entertained?”

Swift was chosen among a strong list of contenders, including Chinese President Xi Jinping, King Charles III, the live-action Barbie movie, and Vladimir Putin.
“While her popularity has grown across the decades, this is the year that Swift, 33, achieved a kind of nuclear fusion: shooting art and commerce together to
release an energy of historic force,” the magazine said about its selection.

This year alone, Swift has broken records with her career-spanning Eras Tour, which is estimated to have grossed over $1.4bn. Her concert film, the Eras Tour
movie, has surpassed $250m at the global box office since its opening weekend in October.
</item 18>

<item 19>
The UK just laid out new rules for the internet — it only gets harder from here (The Verge, 2023-11-09T00:01:00+00:00)
Ofcom’s guidelines, for example, specify that users should be able to easily block users — but Musk has publicly stated his intentions to remove X’s block
feature. He’s clashed with the EU over similar rules and reportedly even considered pulling out of the European market to avoid them. Whitehead declined to
comment when I asked whether X had been cooperative in talks with Ofcom but said the regulator had been “broadly encouraged” by the response from tech firms
generally.

“We think they represent best practice of what’s out there, but it’s not necessarily applied across the board.”

Ofcom’s regulations also cover how sites should deal with other illegal harms like content that encourages or assists suicide or serious self-harm, harassment,
revenge porn and other sexual exploitation, and the supply of drugs and firearms. Search services should provide “crisis prevention information” when users
enter suicide-related queries, for example, and when companies update their recommendation algorithms, they should conduct risk assessments to check that
they’re not going to amplify illegal content.
</item 19>

<item 20>
Fans spot Travis Kelce wearing Taylor Swift-themed friendship bracelet before she attended his game (The Independent - Life and Style,
2023-09-26T22:05:34+00:00)
Travis’ teammates also showed up to the after-party, as well as his mom, Donna Kelce. The party lasted until 2 am.”

The late-night outing came days after the NFL star officially addressed ongoing dating rumours about him and the “Anti-Hero” singer. During an episode of The
Pat McAfee Show on 21 September, he mocked his brother Jason Kelce for joking that he “100 per cent” believed his younger sibling was dating Swift.

“It’s hilarious how much traction this has actually gotten, right now it’s like a game of telephone,” Kelce said. “Where everybody’s whispering in each other’s
ears and hearing random stuff. No one actually knows what’s going on, especially when you got Jason Kelce on live television telling people just both sides - he
doesn’t know, it’s true, this and that.”

He also noted that he was still open to pursuing a relationship with Swift, revealing that he subtly asked if she’d want to attend one of his football games.
</item 20>

<item 21>
Subtle as a sledgehammer, a pop icon returns (The Age, 2023-11-30T18:30:00+00:00)
That these songs are so interesting makes the album’s overemphasis on understated ballads frustrating. Songs like opener Cut My Hair, Grave and Stay Done are
slick but dour affairs, the classic Tedder formula. Messier, which weirdly is not another Canadian nod to ice hockey great Mark, shows McRae has the range, a
bitter ballad where she allows her vocals to get raw and unhinged.

But the real pleasure of Think Later lies in McRae’s idiosyncrasies and their potential; she’s a throwback in the classic singing-dancing Britney mould. With a
pop landscape led by serious singer-songwriters like Taylor Swift, SZA, Rodrigo and Eilish; Dua “go girl, give us nothing” Lipa; the fame-trolling Doja Cat; and
the introverted to the point of obscurity PinkPantheress, there’s a vacancy for McRae’s particular set of popstar skills. If she’s greedy enough, the platform
feels like it’s hers to grab.
</item 21>

<item 22>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
Since then, Swift has released four “Taylor’s Version” albums: Fearless (Taylor’s Version) in April 2021, Red (Taylor’s Version) in November 2021, Speak Now
(Taylor’s Version) in July 2023, and 1989 (Taylor’s Version) in October 2023.

“It’s not lost on me that the two great catalysts for this happening were two horrendous things that happened to me,” Swift said, when asked about the success
of her tour. “The first was getting cancelled within an inch of my life and sanity. The second was having my life’s work taken away from me by someone who hates
me.”

While Swift is arguably more famous now than ever before, the Grammy winner revealed that the constant attention and swarms of paparazzi won’t stop her from
living her life. There’s also constant rumours surrounding her personal life, specifically rumours about her relationship with Alwyn that her publicist, Tree
Paine, was forced to publicly deny.
</item 22>

<item 23>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
Some found issue with these changes, but the NFL said this is a "pop cultural moment" and they are acting as such.

"We frequently change our bios and profile imagery based on what's happening in and around our games, as well as culturally," the NFL wrote in a statement. "The
Taylor Swift and Travis Kelce news has been a pop cultural moment we've leaned into in real time, as it's an intersection of sport and entertainment, and we've
seen an incredible amount of positivity around the sport."

Oct. 6: Travis and Jason think the NFL is doing too much

The NFL is really digging into the Swift-Kelce coverage, and not everyone is a fan, including the people involved.

"I think it's fun when they show who's at the game," Travis said. "I think it brings a little bit more to the atmosphere, brings a little bit more to what
you're watching. But at the same time, they're overdoing it a little bit."
</item 23>

<item 24>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“I appreciate you always trying to make it to both of our games.”

“She also told me thank you because she was in an alternate universe, she was sitting there with Deadpooland Wolverine,” Kelce added, referencing Reynolds’ and
Jackman’s respective superhero movie characters. “It was a hot ticket, man, you know what I’m saying? That suite was rockin’.

“They were enjoying themselves. Somebody told me that everybody was enjoying themselves in that suite,” Kelce said.

Not only has NFL viewership increased since Swift began attending her rumoured boyfriend’s games, but jersey sales for the Chiefs tight end have reportedly
spiked by 400 per cent, according to a report from the NFL’s e-commerce partner, Fanatics.

Following critcism the league is focusing too much on Swift, the NFL responded with an official statement handed to People on 4 October.

“We frequently change our bios and profile imagery based on what’s happening in and around our games, as well as culturally,” the message read.
</item 24>

<item 25>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
Image source, Getty Images Image caption, 1989 was seen as a risk by Taylor's record label, but ended up becoming her biggest-selling album to date

5) All You Had To Do Was Stay

Traditionally, track five on a Taylor Swift album is the record's most raw and vulnerable moment - but All You Had To Do Was Stay is no Dear John or All Too
Well.

Instead, it's a big disinterested "nope" to an ex who comes back begging for a second chance.

The song came to Taylor in a dream where her ex turned up at the door and, instead of giving him a piece of her mind, all that came out was a high-pitched plea
to "stay".

When she woke, she recorded the sound into her phone and decided to base a song around it. Only this time, she got to say everything she wanted.
</item 25>

<item 26>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
At what point did I promise to stay 17 for the rest of my life?”

What she knows now, she writes, “is that every part of normal life had been stripped from me – going out in public without becoming a headline, making normal
mistakes as a new mother of two babies, feeling like I could trust the people around me. I had no freedom and yet also no security. At the time I was also
suffering, I now know, from severe postpartum depression.” It left her suicidal. “I’ll admit it, I felt that I couldn’t live if things didn’t get better.”

She knows she is trapped in a state of arrested development

It’s often said that famous people are frozen in time at the age they became famous, but Britney was never allowed to be a real child, nor a real adult. Her
2001 single I’m Not a Girl, Not Yet a Woman may be her most prescient recording; she is painfully conscious of this divide.
</item 26>

<item 27>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
“I already read it and I’m very proud of her,” he told the outlet. “She put a lot of work into it, and it was very hard. I’m definitely excited, and I’m
extremely proud of her. It was a very tough one [to write].”

The Woman in Me is due for release on 24 October in the US and UK.
</item 27>

<item 28>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

In her forthcoming memoir, The Woman in Me, Britney Spears is expected to reflect on some of the most pivotal moments in her life, including her relationships.

Over the years, the pop star’s love life has continued to make headlines. Most recently, her ex-husband Sam Asghari filed for divorce after only 14 months of
marriage.
</item 28>

<item 29>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
That same day, the fitness instructor officially filed for divorce, listing the date of separation as 28 July 2023 and citing "irreconcilable differences" as
the reason for the split.

In a statement posted online, Asghari said: “After six years of love and commitment to each other my wife and I have decided to end our journey together. We
will hold onto the love and respect we have for each other and I wish her the best always. S*** happens. Asking for privacy seems ridiculous so I will just ask
for everyone including the media to be kind and thoughtful.”

Days before Spears’ memoir release date, Asghari revealed that he had obtained an early copy of the book. In an interview with TMZ on 13 October, he explained
that he wasn’t worried about anything being written in the book that could paint him in a negative light.

“I already read it and I’m very proud of her,” he told the outlet.
</item 29>

<item 30>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
At the same time, we must help artists achieve their greatest creative and commercial potential…” Sir Lucian Grainge on UMG’s decision to license YouTube’s
‘Dream Track’ experiment

Robert Kyncl, CEO of Warner Music Group – and an ex-high flyer at YouTube – commented: “With each major leap in technology, the music industry navigates a fresh
set of challenges and opportunities.

“It’s not always the case that, from the outset, tech platforms partner with artists, songwriters, labels, and publishers to experiment, iterate, and find
possible solutions.

“YouTube is taking a collaborative approach with this Beta. These artists are being offered the choice to lean in, and we’re pleased to experiment and find out
what the creators come up with.”

Why, then, did Sony Music not join its rivals in granting YouTube and ‘Dream Track’ access to any of its active artists’ licensed voices?
</item 30>

<item 31>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
“That’s probably the moment in my life when I had the most passion for music,” she writes. “I was unknown and I had nothing to lose if I messed up.”

After that, her music barely gets a mention in A Woman Like Me. There’s a nod to her breaking records; the era-defining Toxic is dispensed with in a sentence.
The only album that she goes into any kind of detail on is 2007’s cult favourite Blackout, made at the height of her public struggles yet full of potential. The
studio was a refuge from the paparazzi hounding her outside; making a messy DIY video for the single Gimme More may be “by far the worst video I’ve ever shot in
my life”, but the scrappiness meant “more interesting people started noticing and wanting to work with me”. There’s some later love for 2016’s Glory, and she
writes proudly about her 2022 collaboration with Elton John, but says she has no plans to make music at the moment.
</item 31>

<item 32>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
That brief moment of freedom doesn’t last long: a year later, she is ambushed into the conservatorship, which also exercises jurisdiction over her body. “No
matter how much I dieted and exercised, my father was always telling me I was fat,” she writes. Punishing gym routines leave her feeling “out of my mind”. Her
diet is monitored – along with every other detail of her life – while she goes through the motions of her Las Vegas residency. “My body was strong enough to
carry two children and agile enough to execute every choreographed move perfectly onstage. And now here I was, having every calorie recorded so people could
continue to get rich off my body.”

Here I was, having every calorie recorded so people could continue to get rich off my body

On the other side of the conservatorship, she writes, freedom looks like being able to gain weight without anyone “shouting at me”. It’s eating chocolate again.
It’s posting selfies – either nude or clothed – on Instagram.
</item 32>

<item 33>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
Why was I treated as though I were about to burn the place down and murder them all?

She is locked up, put on lithium, subject to relentless testing and mandatory therapy, can’t see her kids or dog, can’t bathe or dress in private or shut the
door to her room, has set bed and waking times. For blood tests, “the tech drawing my blood would be flanked by the nurse, a security guard and my assistant.
Was I a cannibal? Was I a bank robber? Was I a wild animal? Why was I treated as though I were about to burn the place down and murder them all?” She wonders if
her family is trying to kill her. Made slow and sclerotic, “I began to feel like I was being ritually tortured,” she writes, feeling estranged from her own
body. “If the idea of my being in that place was to heal, that was not the effect.”
</item 33>

<item 34>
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
</item 34>

<item 35>
Subtle as a sledgehammer, a pop icon returns (The Age, 2023-11-30T18:30:00+00:00)
Tate McRae’s career, until recently, had a stench of desperation about it. That’s a wild thing to say about someone who’s only 20, but how else to describe the
feeling you get watching an artist who trades explicitly in classic pop moves failing to grab the mode such musical expression necessitates, ie: popularity?
Tate McRae’s Think Later: a second stab at superstardom. Despite her age, the Calgary-born musician’s already had a journey. A professionally trained dancer
since 6, at 13 she finished third on the US version of So You Think You Can Dance and attracted record label attention with songs uploaded to YouTube. In 2020,
her weeper You Broke Me First had a chart moment, leading to her debut I Used To Think I Can Fly in 2022, an intriguing album of thrashy bangers and post-Billie
Eilish sad-pop featuring production from pop titans Greg Kurstin (Adele) and Finneas (Eilish).
</item 35>

<item 36>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
“I’m her first husband, I’m here to crash the wedding.”

After he was arrested for trespassing, vandalism, and battery, a security guard later revealed in court that when Alexander crashed the wedding, he also tried
to enter Spears’ bedroom.

Kevin Federline: 2004 to 2007

(Getty Images)

Kevin Federline and the “Gimme More” singer first met at a club in 2004, before they went on to start their relationship. After just three months of dating, the
two tied the knot in September of that year during a surprise wedding ceremony. Weeks before their one-year wedding anniversary, they welcomed their first
child, son Sean Preston.

In 2006, they welcomed their second son, Jayden James. At the time, Federline was already a father to his daughter Kori Madison, now 20, and son Kaleb Michael,
18, with ex-fiancée Shar Jackson.
</item 36>

<item 37>
‘Mass breach of privacy’: TikTok under fire for tracking users online (The Age, 2023-12-25T18:00:00+00:00)
Senator James Paterson has called for an urgent probe by Australia’s information commissioner. Credit: Alex Ellinghausen “It would be concerning from any
company but is particularly alarming given TikTok is beholden to the Chinese Communist Party and has admitted its China-based employees frequently access
Australian user data. There’s nothing to stop this industrial-scale unauthorised data collection being simply handed over to Chinese intelligence and security
agencies, as TikTok and its employees are obliged to do under Article 7 of China’s National Intelligence Law. “The information commissioner must commence an
urgent investigation into TikTok Australia and use their full range of enforcement powers to protect Australians from this extraordinary surveillance.”

A spokesman for the Office of the Australian Information Commissioner said the agency was monitoring issues relating to TikTok’s handling of personal
information, particularly in light of the findings made by the British Information Commissioner’s Office in an investigation into the company. Loading “The OAIC
will give consideration to the information raised which alleges data scraping in regard to TikTok’s practices,” the spokesman said.
</item 37>

<item 38>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
This is the biggest and riskiest part of the project. While earlier remakes were largely made with a live band, 1989's pop landscapes are full of squelchy,
processed synths and treated vocals.

Fans can now find out how it has turned out - and hear five new tracks from the star's vault, expanding on the themes and relationships she explored on the
original.

Here's a guide to all the songs and what Taylor has said about them.

1) Welcome To New York

"It's a new soundtrack, I could dance to this beat forever more."

We open with a mission statement: The old Taylor can't come to the phone right now, she's dead.

After building her reputation in Nashville, 1989 jettisons the banjos in favour of insistent, needling beats and tales of bohemian nightlife. "A farewell to
twang," the New York Times called it.

Taylor knew change was necessary.
</item 38>

<item 39>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
She accedes in order to retain access to her boys, but questions how she can perform at such a high level when she is perceived as “so sick that I couldn’t make
my own decisions”. She makes futile attempts to escape the arrangement; meanwhile her father sends her to rehab and Alcoholics Anonymous because she has been
taking over-the-counter energy supplements. The women at AA inspire her to start trying to take control over her life but she just hits more walls. Her father
won’t let her remove her IUD to start a family with her new boyfriend, later husband, Sam Ashgari (they have divorced since Britney completed the memoir). After
she objects to a new dance move suggested for her Vegas residency, she is sent to a solitary rehabilitation facility for two months, the most upsetting part of
the book.

Was I a bank robber? A wild animal? Why was I treated as though I were about to burn the place down and murder them all?
</item 39>

<item 40>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
“After what we saw today, we should all be supporting Britney at this time. Regardless of our past, good and bad, and no matter how long ago it was,” Timberlake
wrote on X, formerly known as Twitter. “What’s happening to her is just not right. No woman should ever be restricted from making decisions about her own body.”

Wade Robson: 2001 to 2002

Shortly after her breakup from Timberlake, Spears was rumoured to be dating Wade Robson, a dancer and choreographer who appeared in the music video for her 2009
tune, “(You Drive Me) Crazy”. However, neither Spears nor Robson confirmed these rumours.

Colin Farrell: 2003

(Getty Images)

Back in 2003, Farrell and Spears made headlines when they were spotted holding hands at the premiere of The Recruit, sparking speculation that they were dating.
</item 40>

<item 41>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
One stated goal, according to the lawsuit, was specifically to “grow [Monthly Active People], [Daily Active People] and time spent among U13 kids.”

It’s important to note here that while Meta does not permit accounts to be run by people under 13, there are plenty of ways it can lawfully and safely engage
with that demographic. Some kids just want to watch videos from SpongeBob Official, and that’s fine. However, Meta must verify parental consent and the ways it
can collect and use their data is limited.

But the redactions suggest these under-13 users are not of the lawfully and safely engaged type. Reports of underage accounts are reported to be automatically
ignored, and Meta “continues collecting the child’s personal information if there are no photos associated with the account.” Of 402,000 reports of accounts
owned by users under 13 in 2021, fewer than 164,000 were disabled.
</item 41>

<item 42>
Young Taylor Swift fans go viral for struggling to open the star's CD: 'Making me laugh' (FOX News - Lifestyle, 2023-11-11T10:00:36+00:00)
"Watching the girls grapple with the CD case felt like stepping back in time," Jody, one of the moms, told Fox News Digital.

TAYLOR SWIFT SUPERFAN SPENT NEARLY $9K TO ATTEND 12 ERAS TOUR CONCERTS: ‘A BIG DEAL’

"That moment of pure innocence when the girls first attempted to open the CD case was priceless," Tia, another mom, told Fox News Digital.

"I knew then that we had to flip the camera on to capture the rest of their experience with the CD."

This hilarious moment not only brought laughter to the three moms, but to the scores of viewers who have seen the video on TikTok as well.

Since it was uploaded, the video has garnered over 2.7 million views and 5,952 comments — one written by Taylor Swift herself.

"It’s so wild to think our video went viral and got Taylor Swift's attention!" Lilly shared with Fox News Digital.
</item 42>

<item 43>
Fans spot Travis Kelce wearing Taylor Swift-themed friendship bracelet before she attended his game (The Independent - Life and Style,
2023-09-26T22:05:34+00:00)
The now-viral photo shows how Kelce may have hinted at the ongoing dating rumours before Swift attended his game. The snap showed Kelce posing at the Kelce Car
Jam charity event on Friday 22 September, where he was sporting a beaded friendship bracelet that read: “Vigilante S***”

The beads on the friendship bracelet appeared to reference Swift’s song “Vigilante S***” from her 2022 album, Midnights. In addition to the Swiftie-themed
jewellery, Kelce also wore a white striped shirt with silver chain necklaces, black sunglasses, and black pants for the event.

In the comments, fans both praised and questioned Kelce for the beaded friendship bracelet. Many people also pointed out how fans of the “Bad Blood” singer
famously trade and wear friendship bracelets at Swift’s Eras Tour concerts.
</item 43>

<item 44>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
Jason Trawick: 2009 to 2013

(Getty Images)

Spears and Jason Trawick, a Hollywood agent who worked at WME, started dating in 2009 before getting engaged in December 2011. However, they called off their
engagement in January 2013 and announced they were going their separate ways.

"Jason and I have decided to call off our engagement. I’ll always adore him and we will remain great friends," Spears said in a statement sent by her
representative to ABC News.

Trawick also issued a statement at the time, saying: “As this chapter ends for us a new one begins. I love and cherish her and her boys and we will be close
forever."

David Lucado: 2013 to 2014

Two months after ending her engagement with Trawick, Spears started dating David Lucado, who worked at a legal firm. In August 2014, Spears announced their
split, tweeting: “Ahhhh the single life!”
</item 44>

<item 45>
‘Mass breach of privacy’: TikTok under fire for tracking users online (The Age, 2023-12-25T18:00:00+00:00)
Similar data is sent to Google and Meta, but only after “I consent”, for example, has been ticked. “When The Age and Sydney Morning Herald alerted us to this
issue, we immediately commenced a review of our privacy policy and removed the TikTok pixel from our website. Our investigations are continuing as a priority.
“Like many health organisations, Beyond Blue uses tools such as pixels to help us deliver safe and relevant content to people online.”

A Sportsbet spokesman said: “We use advanced matching, and that’s consistent with targeting advertising methods that a lot of companies use. Our understanding
is they don’t decrypt or use hashed data that has been shared with them.” Loading Kmart did not respond to requests for comment. The tests by this masthead
found that for Google and Meta’s tracking pixels, email addresses and phone numbers were sent to Google and Meta only after a user had consented to the
websites’ privacy policies.
</item 45>

<item 46>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
This law created very specific restrictions around young folks online, limiting data collection and requiring things like parental consent for various actions,
but a lot of tech companies seem to consider it more suggestion than requirement.

You know it is bad news for the company when they request pages and pages of redactions:

This recently happened with Amazon as well, and it turned out they were trying to hide the existence of a price-hiking algorithm that skimmed billions from
consumers. But it’s much worse when you’re redacting COPPA complaints.

“We’re very bullish and confident in our COPPA allegations. Meta is knowingly taking steps that harm children, and lying about it,” AG Bonta told TechCrunch in
an interview. “In the unredacted complaint we see that Meta knows that its social media platforms are used by millions of kids under 13, and they unlawfully
collect their personal info. It shows that common practice where Meta says one thing in its public-facing comments to Congress and other regulators, while
internally it says something else.”
</item 46>

<item 47>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The question remains, why do users prefer Google? And if the answer, as Walker says, is that Google is simply better, the question becomes whether that’s down
to its scale, its longevity, its ubiquity and all the user data it sucks up, which no other company could possibly match.

For the US, which has to prove that Google somehow broke the law to achieve the status quo, this legal case could be an uphill battle. But for the rest of us,
it offers a rare opportunity for some insight into what the tech giant does with its enormous market share. Is it still focused on being the best? Or, as has
been alleged, does it use its ubiquity to squeeze us for money even at the expense of product quality? How ‘organic’ are Google’s results? This month, Wired
posted an opinion article by lawyer and privacy advocate Megan Gray, which alleged that Google had accidentally revealed during the trial that it manipulates
people’s search queries for maximum ad revenue.
</item 47>

<item 48>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
Meta wants to shift the burden of monitoring social media usage among teens back to the app stores — and to parents. In a blog post published today, Meta’s
global head of Safety, Antigone Davis, argues that parents should be responsible for approving their teens’ app downloads and staked Meta’s position in
supporting federal legislation that would require parental approval for app downloads for users under the age of 16.

Guiding its reasoning, Meta pointed to recent Pew research that indicated that 81% of U.S. adults were in favor of requiring parental consent for teens to
create social media accounts. While this may speak to popular opinion around parental sentiment, it doesn’t mean that parents have thought through who should be
responsible for preventing or allowing teens’ access to social media, or how those apps should operate to protect teens.

A coalition of 42 states and D.C. are currently suing Meta over its harms to teens and young users, in part referencing findings from Meta whistleblower Frances
Haugen.
</item 48>

<item 49>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
In an interview withWSJ Magazine, published on 20 November, he described how much he admires her skills as a musician. “I’ve never been a man of words. Being
around her, seeing how smart Taylor is, has been f***ing mind-blowing. I’m learning every day,” he explained.

However, he also acknowledged the heavy public attention around his private life as a result of his relationship, noting he’s “never dated anyone with that kind
of aura around them”. But, according to Kelce, he’s not letting the media affect his relationship.

“But at the same time, I’m not running away from any of it,” he said. “The scrutiny she gets, how much she has a magnifying glass on her, every single day,
paparazzi outside her house, outside every restaurant she goes to, after every flight she gets off, and she’s just living, enjoying life. When she acts like
that I better not be the one acting all strange.”
</item 49>

<item 50>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
Going into more detail of the microtargeting used by the Commission, Mekić wrote: “X’s Transparency Report shows that the European Commission also used
‘microtargeting’ to ensure that the ads did not appear to people who care about privacy (people interested in Julian Assange) and eurosceptics (people
interested in ‘nexit’, ‘brexit’ and ‘spanexit’ or in Victor Orbán, Nigel Farage, or the German political party AfD). For unclear reasons, people interested in
Christianity were also excluded.

“After excluding critical political and religious groups, X’s algorithm was set to find people in the remaining population who were indeed interested in the ad
message, resulting in an uncritical echo chamber. This microtargeting on political and religious beliefs violates X’s advertising policy, the Digital Services
Act – which the Commission itself has to oversee — and the General Data Protection Regulation [GDPR].”
</item 50>

<item 51>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
- Enchanted

Mahomes said he had not met Swift when asked in the postgame press conference, but he did meet her at the afterparty.

"Yea I met her. She's really cool. Good people," Mahomes said, via KSHB 41 in Kansas City. "But like Trav said, imma let them have their privacy and just keep
it moving."

Sept. 27: Kelce breaks his silence

"And they said speak now." -Speak Now

Kelce addressed Swift's attendance on his podcast, saying, "To see the slow-motion chest bumps, to see the high-fives with Mom, to see how Chiefs Kingdom was
all excited that she was there -- that s--- was absolutely hysterical. It's definitely a game I'll remember, that's for damn sure."

He is not going to speak too much more about the relationship, noting that he wants "to respect both of our lives."

"Yeah, my personal life -- that's not so personal.
</item 51>

<item 52>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
But before he could even answer, the answer was given for him.

Sept. 14: Rumors aren't denied

"The rumors are terrible and cruel, but honey, most of them are true." - New Romantics

Of course people were going to ask Jason, who is very close with his brother, whether rumors of the two hanging out were true. He did not confirm them, but he
also did not deny them.

Sept. 17: The references begin

"I watched it begin again." - Begin Again

The rumors began to pick up, and now there were a lot of people, commentators included, making Swift references around Kelce.

When the tight end caught a touchdown pass from Patrick Mahomes, CBS Sports' Ian Eagle said, "Kelce finds a blank space for the score."

This was only the start to many, many, Swift lyrics being referenced during NFL games.

Sept. 21: Kelce sends Swift an invite

"So inviting, I almost jump in."
</item 52>

<item 53>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
ADVERTISEMENT Article continues below this ad

How can you not love Taylor Swift? Most of the 12 Grammy Awardee’s songs are about that warm fuzzy feeling and chemical reaction that we call love. And her
songs have earned the support of 103.7992 million Swifties in the world. Yeah, we don’t have a round figure for that. We have the exact figure up to four
decimals. That’s how much data we have on her. Football has 184 million fans. The league is able to generate a revenue of $18 billion from 184 million. If it
adds 104 (after rounding 103.7992) million to that number, guess how much revenue it will generate? $28 billion. And just like that, their target will be met.
</item 53>

<item 54>
Taylor Swift has already sold over $100 million of tickets for her concert movie. Theaters nationwide brace for impact (Fortune, 2023-10-10T20:11:16+00:00)
After more than 70 years of regulating divisions between exhibition and distribution, the Paramount consent decrees were terminated in 2020 at the urging of the
Department of Justice, with a two-year sunset period that ran until last year.

“Innovation had effectively been stunted,” says Makan Delrahim, the former antitrust chief at the Justice Department who proposed ending the consent decrees.

Delrahim believes “Taylor Swift: The Eras Tour” — as a movie distributed by a theater chain, with nontraditional ticket prices — could “fuel new business models
to save the exhibitors.”

“There will be more appetite to experiment different models for theatrical distribution,” Delrahim says. “The industry needs it and, frankly, so do consumers.”

Meanwhile, “Taylor Swift: The Eras Tour” is poised to become the biggest concert film ever in about two days of release. Not accounting for inflation, 2011’s
“Justin Bieber: Never Say Never” holds that mark with $73.1 million across its entire run.
</item 54>

<item 55>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
It's certainly not her finest work - a vendetta disguised as a pop song, with a ham-fisted chorus that lacks her usual melodic instincts.

Swift hinted in a Rolling Stone interview that the track was about a high-profile female musician, saying the person did something "so horrible" that made them
"straight-up enemies."

Although she tried not to identify the target, it became common knowledge that Katy Perry was in the crosshairs, after allegedly "stealing" Taylor's backing
dancers just before a tour.

Perry confirmed the situation on James Corden's Carpool Karaoke, adding that she "tried to talk to [Swift] about it and she wouldn't speak to me."

The pop divas eventually reconciled in the 2019 video for You Need To Calm Down... but Taylor's still performing Bad Blood on her Eras tour.
</item 55>

<item 56>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
'She dates too many men!") with a defiant "so what?", sounding much less bothered than the girl who'd written Mean as a riposte to a snarky music critic three
years earlier.

Released as 1989's first single, Taylor spent three days shooting a video, codenamed Project Sparrow, that built on the lyrical conceit.

"When I'm at award shows, I have the best time dancing [but] I'm really tall and lanky so I look a little bit like a baby giraffe learning how to walk," she
told a group of young Swifties.

"So all over the internet, it's like,'Taylor Swift looks awkward when she dances'. And as soon as I wrote [Shake It Off] I knew I wanted to do an entire music
video of me awkwardly dancing.

"I'm like, 'Yeah, I do dance awkwardly, but I'm having more fun than you.'"
</item 56>

<item 57>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
The promotion of our proposal is standard normal practice

3. This proposal is about protecting children from sexual abuse https://t.co/zSSAu3684P — Ylva Johansson (@YlvaJohansson) October 13, 2023

“When I made a tweet on the 100% legal [point] that was based on the information I had. But I have to be very open; then I got other information that there
could be question marks on the compliance with the DSA — and I take this very seriously,” she told the committee. “If that is the case then of course there has
to be consequences on that. So that’s why it’s important that we have to look into [it]. Of course we always have to comply with the regulation. There’s no
question about that.”
</item 57>

<item 58>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The example given was replacing a search for “children’s clothing” with “NIKOLAI-brand kidswear”. Loading Google rejected this in very strong terms, saying the
piece was misleading and inaccurate while denying ever altering search terms. Wired removed the article for not meeting its standards, but the degree to which
it was shared on social media and boosted in write-ups at other outlets shows just how willing people are to accept foul play on Google’s part. A suspicion of
privacy invasion and inappropriate data handling follows the company at all times.

Grey herself is a former vice-president at DuckDuckGo, a privacy-focused company founded explicitly to counter giants such as Google. She admits that she may
have misinterpreted the evidence, but maintains that Google manipulates Search to maximise ad revenue. So what does Google say? In a post on X, Google’s
official search liaison, Danny Sullivan, said ad systems do not affect the organic results, i.e. the list of blue links in search results that are not
sponsored.
</item 58>

<item 59>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
Here are a few of the most striking parts of the suit. While some of these allegations relate to practices from years ago, bear in mind that Meta (then
Facebook) has been publicly saying it doesn’t allow kids on the platform, and diligently worked to detect and expel them, for a decade.

Meta has internally tracked and documented under-13s, or U13s, in its audience breakdowns for years, as charts in the filing show. In 2018, for instance, it
noted that 20% of 12-year-olds on Instagram used it daily. And this was not in a presentation about how to remove them — it is relating to market penetration.
The other chart shows Meta’s “knowledge that 20-60% of 11- to 13-year-old users in particular birth cohorts had actively used Instagram on at least a monthly
basis.”

It’s hard to square this with the public position that users this age are not welcome. And it isn’t because leadership wasn’t aware.
</item 59>

<item 60>
Travis Kelce faces backlash after comments about ‘finding a breeder’ resurface amid Taylor Swift romance (The Independent - Life and Style,
2023-10-30T20:56:51+00:00)
In the picture, Swift could be seen standing next to Kelce, reaching to kiss his cheek.

In addition to the kiss, the football star also had the perfect reaction to a fan calling him Swift’s boyfriend. After a fan shouted: “Let’s go Taylor’s
boyfriend” while Kelce was waiting for an elevator, he responded with a small smile on his face and by pumping his fist into the air.

Aside from their appearances at sports events, Swift and Kelce have also been photographed together on other occasions, including a date earlier this month in
New York City after their surprise appearances on the season 49 premiere of Saturday Night Live. At the time, sources alleged to Entertainment Tonight that,
during the date, Kelce got a little too close to Swift’s security personnel and allegedly told her bodyguard to step aside.

However, during an episode of his podcast, Kelce explained what he said to the security, and clarified that he didn’t push the bodyguard.
</item 60>

<item 61>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Stay tuned.

It’s kind of weird how The Beatles Now And Then has somehow slipped into the band’s canon – while enjoying modern chart success at the same time. How involved
were you in that project and what was your experience of it?

Never in a million years would I have thought I’d be involved in releasing a brand-new single from The Beatles. Arjun and I got a preview of the song from Jeff
Jones at Apple Corp earlier this year, and began planning and strategizing on a global level with him, along with UMG UK and [Universal Music Enterprises
President and CEO] Bruce Resnikoff and his team.

The whole experience has been a “pinch me” moment. The Beatles mean the world to me — I’m a massive lifelong fan and they are such an important part of our
company’s DNA.
</item 61>

<item 62>
Subtle as a sledgehammer, a pop icon returns (The Age, 2023-11-30T18:30:00+00:00)
For an album that’s supposed to be McRae’s bold, confident, cheeky makeover, parts of it lack spark. Tellingly, the best songs on the album – Exes, Hurt My
Feelings and Guilty Conscience – follow the Greedy template: skittering Timbaland-style beats recalling Y2K-era pop, all syncopated and staccato and sultry
kiss-offs to dumb boys. They feel strong and personally nostalgic – like McRae’s nodding to her countrywoman Nelly Furtado’s classic mid-’00s run – but driven
by McRae’s playfulness. We’re Not Alike shows another promising side to McRae’s sound, a post-punky thing built on an Interpol-ish riff that slyly builds into
something anthemic, recalling her pal Olivia Rodrigo’s sleeper Guts track, Pretty Isn’t Pretty (the post-punk revival has officially returned to pop, it seems).
</item 62>

<item 63>
The UK just laid out new rules for the internet — it only gets harder from here (The Verge, 2023-11-09T00:01:00+00:00)
“We agree as a platform that we have responsibilities,” MacKinnon says, but “when you’re a nonprofit and every hour of work is zero sum, that’s problematic.”

Ofcom’s Whitehead admits that the Online Safety Act and Digital Services Act are more “regulatory cousins” than “identical twins,” which means complying with
both takes extra work. She says Ofcom is trying to make operating across different countries easier, pointing toward the regulator’s work setting up a global
online safety regulator network.

Passing the Online Safety Act during a turbulent era in British politics was already difficult. But as Ofcom begins filling in its details, the real challenges
may be only beginning.
</item 63>

<item 64>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
“My proposal would not mean that all communication will be scanned. Compared to the situation today it will be much more limited,” she claimed, referencing the
temporary ePrivacy derogation that currently gives messaging firms a legal basis to scan non-encrypted content for CSAM (but is intended to be replaced by the
proposed regulation which, critics contend, will force platforms to scan end-to-end encrypted content too). “Today companies are allowed to scan if they search
for child sexual abuse material. That’s why we receive these 5.2 million videos and pictures and grooming attempts — 70% from private communication. If my
proposal is adopted, this will be limited.”

She also emphasized how the proposal first requires in-scope platforms to deploy prevention measures to try to stop the spread of CSAM and/or prevent abuse of
their tools by people intent on abusing children. “First comes prevention. Only if prevention is not enough, then you might be allowed to do detection — but
only after a court decision,” she said.
</item 64>

<item 65>
Taylor Swift has already sold over $100 million of tickets for her concert movie. Theaters nationwide brace for impact (Fortune, 2023-10-10T20:11:16+00:00)
Swift’s camp was motivated to get the film out even as her stadium tour continues internationally. The tour, which is projected by Pollstar to gross some $1.4
billion, crashed Ticketmaster’s site, saw sky-high resale mark-ups and left many fans priced out.

The movie, directed by Sam Wrench, would be a way for millions more to experience the Eras Tour. Adult tickets are being sold for $19.89, a reference to her
birth year and 2014 album, a re-recording of which is due out Oct. 27. That’s higher than the average movie ticket but several thousand less than many tickets
to see Swift live.

It’s arriving uncommonly fast, too, just a little over two months since the SoFi shows. Speed was one reason Swift’s father, Scott Swift, is said to have sought
out a direct deal with AMC. Swift produced the film, herself, and, with 274 million followers on Instagram, didn’t need a studio to promote it.
</item 65>

<item 66>
‘Mass breach of privacy’: TikTok under fire for tracking users online (The Age, 2023-12-25T18:00:00+00:00)
A TikTok spokeswoman denied the pixel breaches Australia’s privacy laws. “We strongly reject the suggestions outlined by Civic Data and are disappointed that a
company would deliberately try to mislead or scare companies without regard to current law or the information available,” she said.

“Pixel usage, which is voluntary for our advertising clients to adopt, is an industry-wide tool used to improve the effectiveness of advertising services. Our
use of this tool is compliant with all current Australian privacy laws and regulations, and we dismiss any suggestion otherwise.” The China connection In 2016,
China designated big data a “fundamental strategic resource”, and four years later its government designated data as the fifth “factor of production”, joining
land, labour, capital and technology. Its national intelligence laws allow the ruling Communist Party to pull data upon request from companies based in the
nation.
</item 66>

<item 67>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
After months of court discussions, Federline rejected Spears’s child support proposal and instead doubled his request to $40k a month. A settlement was finally
reached between the two parties in September 2018, with Spears increasing her child support payments to Federline from $20,000 to $35,000 a month.

Amid her father’s health crisis and ongoing emotional distress, Spears voluntarily checked into a mental health treatment facility in 2019. After hearing the
news, Federline’s attorney Mark Kaplan told Entertainment Tonight: “Kevin commends Britney for recognising that she needs to take a step back and that she is
taking the reasonable steps to dealing with her situation in a responsible way. He wishes everyone well.” That same year, Federline was granted 70 percent
custodial rights and Spears 30 per cent.

After years with her father in control of her finances and personal life, Spears was finally granted freedom from her conservatorship in November 2021.
</item 67>

<item 68>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
"I just wrote it down, and closed the book and put it back on my nightstand, like, 'Oh, that was fun'.

"Then all of a sudden in my head, I started hearing this melody - and that's when I realised it was going to be a song."

12) I Know Places

Continuing the theme of thwarted love, I Know Places was fuelled by Taylor's increasing anxiety over holding down relationships in the spotlight.

"I was like, 'No-one's gonna sign up for this. There are just too many cameras pointed at me, there are too many ridiculous elaborations on my life'," she told
the Grammy Museum.

"But I decided to write a love song [about] what would I say if I met someone really awesome and they were like, 'Hey, I'm worried about all this attention you
get'.

"So I wrote this song about, 'Hey, I know all these places we could hide. We can outrun them'."
</item 68>

<item 69>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
"'Taylor wants a guy that's into his career, does his own thing, but is also supportive and understands her,' the source added, "and Travis fits those
qualities.'"

Sept. 25: Kelce jersey sales skyrocket

Call it what you want; I'll call it the Taylor Swift effect. Since Swift attended the Chiefs game, there was a 400% increase in Kelce jersey sales, his podcast
is No. 1 overall on Apple, he gained over 380,000 Instagram followers, and 24.3 million people watched the game, making it the No. 1 game last week, according
to Front Office Sports.

There has also been triple the "Chiefs" searches on web and triple the Chiefs ticket sales on Stubhub.

Sept. 25: Belichick weighs in on the matter



New England Patriots head coach does not always comment on situations that take place in the game, but he was fully ready with a sound bite on the Kelce-Swift
situation.
</item 69>

<item 70>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Here, MBW gets into it with Jubelirer regarding her first two years in charge at CMG – and, particularly, how she’s overcome the challenge of quelling, and then
re-energizing, one of the most iconic label brands in existence…

Capitol Music Group is in significantly stronger shape than it’s been for a while. It also feels meaningfully influential in pop culture – with several tracks
in TikTok’s end-of-year / most popular playlists. It’s fair to say things looked less steady when you took over as CEO & Chair in 2021. You had to right some
turbulence…

Be careful what you wish for, right [laughs]?
</item 70>

<item 71>
When pop culture and sport collide: A timeline of Taylor Swift’s NFL takeover (The Age, 2023-09-26T05:26:05+00:00)
Swift’s name began popping up everywhere on the podcast, including during conversations about... facial hair?

In August, the brothers discussed Kelce’s moustache, which he grows every year in honour of the Chief’s head coach, Andy Reid. When asked if he knew what Swift
thought of the ’stache, he remained cheekily confident. “We’re not going to bring up Taylor Swift in this episode,” he says, “But something tells me she’s going
to like it.” There was a clear suggestion Kelce had made contact with Swift, and was even going to meet her. Shortly after that remark, Kelce took a week off
training to visit New York City, according to Vulture. Coincidentally, this happened to be while Swift was re-recording her 1989 tracks in the city. Welcome to
New York

The suspicion the two were actually spending time together in New York was seemingly confirmed in September when it was reported they had been “quietly hanging
out” for months.
</item 71>

<item 72>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
The European Union’s home affairs commissioner, Ylva Johansson, has confirmed the Commission is investigating whether or not it broke recently updated digital
governance rules when her department ran a microtargeted political ad campaign aiming to drive support for a controversial child sexual abuse material
(CSAM)-scanning proposal she’s spearheading.

But at a committee hearing in the European Parliament today she deflected MEPs’ enquiries for her to give more details about the ad campaign.

The governance regulation concerned is the Digital Services Act (DSA), which includes provisions relating to online advertising — including a prohibition on the
use of sensitive personal data, such as political opinions, for targeting ads. While the ads in question ran on X (formerly Twitter) — which is already expected
to be compliant with the DSA, having been designated by the Commission as a so-called Very Large Online Platform (VLOP) back in April.

The Commission itself, meanwhile, not only proposed this pan-EU law but is responsible for oversight of VLOPs’ DSA compliance.
</item 72>

<item 73>
Young Taylor Swift fans go viral for struggling to open the star's CD: 'Making me laugh' (FOX News - Lifestyle, 2023-11-11T10:00:36+00:00)
CDs were first introduced in 1982, according to the tech company Philips' website.

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

Philips, along with Sony, co-developed the technology, which is a portable medium that can record, store and play back audio, video and other data in digital
form.

In 2001, Apple introduced iTunes, a platform that sold digital songs online for just 99 cents each, according to the Smithsonian’s National Museum of American
History.

iTunes made purchasing music so easy and affordable that it's virtually replaced the CD in 2023.

In the words of Taylor Swift, it is safe to say that "everything has changed" for these three "Swifties" since this viral moment.

CLICK HERE TO GET THE FOX NEWS APP

"Their delightful encounter with a seemingly antiquated piece of technology, the CD, has captured the attention of Taylor Swift herself, transforming their
genuine moment into an unforgettable event," Schmidt said.
</item 73>

<item 74>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
Per a Deadline report, NBC accumulated an average of 27m viewers, with a total of 29m tuning in during the second quarter.

“That’s gotta be an NFL record right there,” Jason told his younger brother, as he noted that about two million viewers were estimated to be female. “I think a
few of them might have been there for Deadpool and, uh, Taylor.”

In the YouTube comments under the New Heights video podcast, fellow fans shared their opinions on the NFL’s coverage. “I agree the NFL needs to calm down.
Pissing off football fans is not how you repay your boi [sic] for all he’s done for the sport,” one person wrote.

Another remarked: “Pity Taylor. All she ever wanted was to watch the football game. Now she’s being blamed and hated left and right.”

“The NFL needs to seriously tone it down and let Trav and Tay explore this beautiful thing they have going on in peace,” someone else said.
</item 74>

<item 75>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Taylor Swift has officially been named Time’s 2023 Person of the Year.

On Wednesday 6 December, the magazine announced Swift had earned the honour after an “editors’ assessment of the individual who most shaped the headlines over
the previous 12 months, for better or for worse”.

The recognition of Swift comes on the heels of a whirlwind year for the popstar, whose Eras Tour dominated ticket sales in 2023.
</item 75>

<item 76>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
She suffers from postnatal depression and feels hopeless about her ability to protect her sons: “I got a little depressed once I was no longer keeping them safe
inside my body … I wanted them back inside me so the world couldn’t get at them.”

Every part of normal life had been stripped from me. I had no freedom and yet also no security

She has a keen sense of injustice regarding a perceived contract that she never signed with the public and the press. “They just kept acting like I owed it to
them to let the men who kept trying to catch me looking fat take photos of my infant sons.” Her postpartum body and shots of her without makeup were treated as
“some kind of a sin – as if gaining weight was something unkind I’d done to them personally, a betrayal. At what point did I promise to stay 17 for the rest of
my life?”
</item 76>

<item 77>
Travis Kelce faces backlash after comments about ‘finding a breeder’ resurface amid Taylor Swift romance (The Independent - Life and Style,
2023-10-30T20:56:51+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Travis Kelce’s previous comments about having children have sparked controversy amid his ongoing romance with Taylor Swift.

The Kansas City Chiefs player, 34, first made the remarks about starting his own family during a February 2023 episode of his and his brother Jason Kelce’s
podcast, New Heights. The episode resurfaced after a source claimed to Yahoo Entertainment that Swift and Travis Kelce “have talked about kids” within the next
year.
</item 77>

<item 78>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
It's so weird to look back on that - you've got heaping piles of discarded songs that I really loved when I wrote them and I still love now.

"I just need each album to have its own sound and if it doesn't fit that sound, it doesn't matter if it's a great song to me."
</item 78>

<item 79>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
Not to mention her rumoured relationship with Kansas City Chiefs tight end Travis Kelce caused a 400 per cent spike in NFL jersey sales.

Since her first NFL appearance in September, Swift’s occasional attendance at Kelce’s games has received pushback from NFL fans who believe her presence is
distracting from the game itself. “I’m just there to support Travis,” Swift admitted. “I have no awareness of if I’m being shown too much and pissing off a few
dads, Brads, and Chads.”

She playfully added: “Football is awesome, it turns out. I’ve been missing out my whole life.”

The “Bad Blood” singer revealed that their romance began when Kelce gave her shoutout on his podcast, admitting he attempted to give Swift his phone number
after one of her Eras Tour shows. The pair immediately began “hanging out” and by the time she attended her first Chiefs game in September, they were already a
couple. “I think some people think that they saw our first date at that game?
</item 79>

<item 80>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
And these actions reportedly don’t cross between platforms, meaning an Instagram account being disabled doesn’t flag associated or linked Facebook or other
accounts.

Zuckerberg testified to Congress in March of 2021 that “if we detect someone might be under the age of 13, even if they lied, we kick them off.” (And “they lie
about it a TON,” one research director said in another quote.) But documents from the next month cited by the lawsuit indicate that “Age verification (for under
13) has a big backlog and demand is outpacing supply” due to a “lack of [staffing] capacity.” How big a backlog? At times, the lawsuit alleges, on the order of
millions of accounts.

A potential smoking gun is found in a series of anecdotes from Meta researchers delicately avoiding the possibility of inadvertently confirming an under-13
cohort in their work.

One wrote in 2018: “We just want to make sure to be sensitive about a couple of Instagram-specific items.
</item 80>

<item 81>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
The lawsuit argues that “Meta does not obtain—or even attempt to obtain—verifiable parental consent before collecting the personal information of children on
Instagram and Facebook… But Meta’s own records reveal that it has actual knowledge that Instagram and Facebook target and successfully enroll children as
users.”

Essentially, while the problem of identifying kids’ accounts created in violation of platform rules is certainly a difficult one, Meta allegedly opted to turn a
blind eye for years rather than enact more stringent rules that would necessarily impact user numbers.

Meta, for its part, said in statements that the suit “mischaracterizes our work using selective quotes and cherry-picked documents,” and that “we have measures
in place to remove these [i.e. under-13] accounts when we identify them. However, verifying the age of people online is a complex industry challenge.”

Here are a few of the most striking parts of the suit.
</item 81>

<item 82>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
“Over the years, I’ve learned I don’t have the time or bandwidth to get pressed about things that don’t matter,” Swift told Time. “Yes, if I go out to dinner,
there’s going to be a whole chaotic situation outside the restaurant. But I still want to go to dinner with my friends.

“Life is short. Have adventures. Me locking myself away in my house for a lot of years - I’ll never get that time back,” she added. “I’m more trusting now than
I was six years ago.”
</item 82>

<item 83>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
She explained that she doesn’t necessarily pay attention to the cameras and fans around her in those stadiums because she is watching her boyfriend play.

(Denver Post via Getty Images)

“I’m just there to support Travis,” she said. “I have no awareness of if I’m being shown too much and pissing off a few dads, Brads, and Chads.”

When discussing how many Swifties have now started watching NFL games since she started dating Kelce, she quipped about how much she likes the sport. “Football
is awesome, it turns out,” she joked. “I’ve been missing out my whole life.”

Swift’s effect on the NFL didn’t go unnoticed in October, as one game between the Chiefs and New York Jets - which she attended with some of her famous friends
- became the most-watched Sunday NFL show since the Super Bowl LVII in February 2023.
</item 83>

<item 84>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
When she returns home from the forced stint in a brutal rehab facility, she finds that her parents have thrown away her childhood things, including a binder
full of her poetry. “I felt an overwhelming sadness. I thought of the pages I’d written through tears. I never wanted to publish them or anything like that, but
they were important to me. And my family had thrown them in the trash, just like they’d thrown me away.” She resolves to start over with a new notebook. “In
that moment I made peace with my family,” she writes. “By which I mean that I realised I never wanted to see them again, and I was at peace with that.”

Britney writes that she is working to feel “more compassion than anger” towards them. “It’s not easy.”
</item 84>

<item 85>
‘Mass breach of privacy’: TikTok under fire for tracking users online (The Age, 2023-12-25T18:00:00+00:00)
China’s National Intelligence Law of 2017 requires all organisations and citizens to “support, assist and co-operate with the state intelligence work”, and the
Australian government this year banned TikTok on government devices over security concerns related to China’s intelligence laws. Governments from Britain,
Canada, France and New Zealand have also banned the app from official devices.

Jocelinn Kang, technical specialist at the Australian Strategic Policy Institute, said data from a tracking pixel could be aggregated across websites, apps and
social media platforms. She said pixel tracking could identify users through their “browser fingerprint” – a combination of their IP address, browser and system
details. Chinese President Xi Jinping. China’s national intelligence laws allow the government to pull data upon request from companies based there. Credit:
Reuters “However, when more identifying data such as email and phone number is associated with a user, their web activity can be better linked,” Kang said.
</item 85>

<item 86>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
“I learned real fast how much of a whirlwind the press and everything was.”

After just three months of dating, the two tied the knot in September 2004 during a surprise wedding ceremony in Studio City, California. Federline was 26 years
old at the time, while Spears was just 22. Earlier that year, Spears was also married to her childhood friend Jason Alexander, but their marriage was annulled
after just 55 hours.

The former couple welcomed their first child, son Sean Preston, weeks before their one-year wedding anniversary, and their second son Jayden James in 2006. At
the time, Federline was already a parent to his daughter Kori Madison, now 21, and son Kaleb Michael, 19, with ex fiancée Shar Jackson.

Just eight weeks after the birth of their second child, Spears filed for divorce from Federline in November 2006, citing “irreconcilable differences”.
</item 86>

<item 87>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
How do you not get that? That's called images right there."

Oct. 1: Swift attends Chiefs-Jets

"Welcome to New York, it's been waiting for you," - Welcome to New York

OK, so the Jets technically play in New Jersey, but we're just basing this off their name. Swift went to her second consecutive Chiefs game, showing up with
some famous friends, Blake Lively, Ryan Reynolds and Hugh Jackman. In the week leading up to the game, there were reports that the singer would be at the game.
The Chiefs defeated the Jets 23-20.

Oct. 5: NFL defends itself

Swift coverage is everywhere and the league even changed their social media bio to one of the singer's lyrics. The league's X (formerly Twitter) bio to read,
"NFL (Taylor's Version)," while their Instagram account read, "Chiefs are 2-0 as Swifties."
</item 87>

<item 88>
Fans spot Travis Kelce wearing Taylor Swift-themed friendship bracelet before she attended his game (The Independent - Life and Style,
2023-09-26T22:05:34+00:00)
“I threw it out there, I threw the ball in her court,” he said. “I told her, you know, I’ve seen you rock the stage in Arrowhead [Stadium], you might have to
come see me rock the stage in Arrowhead and see which one’s a little more lit. So, we’ll see what happens in the near future.”

Back in July, Kelce first confessed that he tried - and failed - to give Swift his number by giving her a friendship bracelet at one of her Eras Tour concerts.
“I was disappointed that she doesn’t talk before or after her shows, because she has to save her voice for the 44 songs that she sings,” he explained to his
brother on their podcast.

“So I was a little butthurt I didn’t get to hand her one of the bracelets I made for her,” Kelce said.
</item 88>

<item 89>
When pop culture and sport collide: A timeline of Taylor Swift’s NFL takeover (The Age, 2023-09-26T05:26:05+00:00)
The first link between Swift and Kelce was established in 2016, when Kelce – who helped bring his team to Super Bowl victory in both 2020 and 2023 – played the
classic game “Kiss, Marry, Kill”. Speaking with AfterBuzz TV, Kelce was given the options of Swift, Katy Perry and Ariana Grande. He said he’d ultimately kill
Grande, marry Perry and kiss Swift. That was about six years ago, but it has more recently set tongues wagging as fans wondered how long the plan for them to
meet has been in the works. Cruel Summer Fast-forward seven years, and things started to heat up. In July, speaking on the podcast he shares with his brother,
New Heights, Kelce said he intended to give Swift a friendship bracelet with his number on it during her Eras Tour concert in Kansas City. Unfortunately, the
bracelet never made it to her wrist or his digits to her phone.
</item 89>

<item 90>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
Taylor Swift's biggest album 1989 returns with new tracks from the vault Published 27 October

Image source, Getty Images Image caption, Taylor Swift's 1989 tour sold 2.2m tickets and earned more than $250m at the box office

On Friday, Taylor Swift released a new version of 1989 - the biggest-selling album of her career, and the one that definitively turned her into a pop star.

Featuring hits like Shake It Off, Blank Space and Style, it was originally written during the 2013-14 Red Tour, with demos stored on her phone in a folder named
"Sailor Twips".

Awarded a Grammy for album of the year, it has spent 325 weeks in the UK charts.

But now she has re-recorded it as the latest part of an ongoing campaign to regain control of her work, after an investment company bought her master tapes in
2019.

This is the biggest and riskiest part of the project.
</item 90>

<item 91>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
We can outrun them'."

Image source, Getty Images Image caption, The 1989 tour saw almost the entire album played every night

13) Clean

Co-written with indie-pop auteur Imogen Heap, 1989's original album closer is very much the palette cleanser its title suggests.

For once, the cavernous 1980s drums are swapped for the plucked keys of a Zimbabwean mbira, while a weary Taylor emerges from the ruins of a relationship.

And the song prompts one of her best lyrics - establishing drought as a metaphor for emotional desolation ("the flowers that we'd grown together died of
thirst") before she's reborn in the cleansing waters of a rainstorm: "When I was drowning, that's when I could finally breathe / And by morning, gone was any
trace of you, I think I am finally clean."

The song is all about the necessity of pain, she told Popcrush.
</item 91>

<item 92>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
After her split from Timberlake, she likens herself to Benjamin Button. “Somehow that year, in becoming more vulnerable I started to feel like a child again.”

The situation worsens amid postnatal depression. “It was as if some part of me became the baby,” she writes in an apologetic section about transferring her
frustrations on to her interior decorator. “One part of me was a very demanding grown woman yelling about white marble, while another part of me was suddenly
very childlike.”

When she is placed under the conservatorship, she not only regresses, but feels dehumanised by the constant scrutiny. “I became a robot. But not just a robot –
a sort of child-robot. The conservatorship stripped me of my womanhood, made me into a child.”
</item 92>

<item 93>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
The former employee had provided to news outlets a treasure trove of documents that appeared to indicate Meta understood the harms it was causing — including
things like body image issues among teens — but didn’t take action. Instagram head Adam Mosseri was later hauled before Congress in December 2021 to defend the
app’s teen safety record, but so far, legislators have not come to any decision about how to regulate teen usage of these platforms.

Instead, Meta began regulating itself, adding new defaults and features that would restrict teens’ access to content on its apps, protect their privacy and
limit ad targeting to teens, as well as introducing parental controls.

In more recent weeks, a second Meta whistleblower, Arturo Bejar, has come forward to express concerns that Instagram’s approach to protecting teens wasn’t
working to keep them safe from sexual predators and unwanted sexual advances and harassment. Hired as a consultant on the matter, Bejar eventually blew the
whistle on Meta after seeing issues remain unresolved following years of work.
</item 93>

<item 94>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
After her split from Justin Timberlake, she dreams about quitting pop and opening a shop: “With the gift of hindsight I can see that I hadn’t given myself
enough time to heal from the breakup,” she writes – though her requests for a break are not only turned down, but interpreted as a potential sign of sedition to
be quashed and interrogated.

In this restrictive environment, small kindnesses take on an outsized significance, like Paris Hilton encouraging her “to have fun for the first time in a long
time”, leading to some infamous nights out with the heiress and Lindsay Lohan. Once again, Britney is seen as stepping out of bounds, potentially damaging her
earning potential. One night she has her mother babysit her sons; when she returns home tipsy, Lynne Spears screams at her, she writes. “The shame I felt killed
my heart. I stood there, reeling, and thought, OK, I guess it’s forbidden for me to party.”
</item 94>

<item 95>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
Timberlake proves to be the last person you’d call in a crisis. “At some point he thought maybe music would help, so he got his guitar and he lay there with me,
strumming it,” she writes. Almost as embarrassing is husband Kevin Federline’s attempt to start a music career. “He really thought he was a rapper now,” she
writes, with the bafflement of someone who has never known pretension. “Bless his heart – because he did take it so seriously.”

Motherhood leaves her vulnerable

When Britney gets pregnant with her first son, she initially thinks it might protect her: “I wanted everyone to stay away: stand back! There’s a baby here!”
Inevitably, it doesn’t work out that way. The paparazzi become aggressive, particularly once she has her kids in quick succession – becoming pregnant a second
time three months after giving birth to her first.
</item 95>

<item 96>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
“It saddens me to hear that my ex husband has decided to discuss the relationship between me and my children … As we all know, raising teenage boys is never
easy for anyone,” she wrote. “It concerns me the fact that the reason is based on my Instagram … It was LONG before Instagram … I gave them everything … Only
one word: HURTFUL.”

Asghari went on to accuse Federline of using their sons to “vilify” his wife, and claimed her ex-husband’s “gravy train will end soon, which probably explains
the timing of these hurtful statements.”

“There is no validity to his statement regarding the kids distancing themselves and it is irresponsible to make that statement publicly,” Asghari wrote on
Instagram.

Following Federline’s comments, Spears’s attorney Mathew Rosengart said in a statement obtained by Variety that Federline has created “legal issues” for
himself, after posting private videos of Spears sternly speaking with her children without her consent.
</item 96>

<item 97>
Travis Kelce says he tried to delete his ‘nonsense’ tweets before they went viral (The Independent - Life and Style, 2023-11-25T14:50:53+00:00)
In an interview withWSJ Magazine published on 20 November, Kelce described how much he admires Swift’s skills as a musician. “I’ve never been a man of words.
Being around her, seeing how smart Taylor is, has been f***ing mind-blowing. I’m learning every day,” he explained.

Although he acknowledged the public attention his personal life has received because he’s “never dated anyone with that kind of aura around them,” Kelce
specified that he’s not letting the media affect his relationship.

“But at the same time, I’m not running away from any of it,” he said. “The scrutiny she gets, how much she has a magnifying glass on her, every single day,
paparazzi outside her house, outside every restaurant she goes to, after every flight she gets off, and she’s just living, enjoying life.

“When she acts like that I better not be the one acting all strange.”
</item 97>

<item 98>
‘Mass breach of privacy’: TikTok under fire for tracking users online (The Age, 2023-12-25T18:00:00+00:00)
Loading “This raises serious privacy concerns regarding the lack of transparency, misuse of personal information and disregard for consent requirements under
current regulations such as the Privacy Act 1988. Civic Data’s recommendation is that all Australian businesses consider removing the TikTok pixel and other
TikTok integrations from their platforms if they cannot guarantee that the data usage matches the consent given by consumers.” Civic Data’s clients include
accounting software company Xero, Ticketek, Carsales, RACV and BlueScope. Call to protect Australians Senator James Paterson has called for an urgent probe by
Australia’s information commissioner.

Paterson, the Coalition’s cybersecurity spokesman, this year chaired a committee into foreign interference through social media that grilled TikTok executives.
“This is a very serious and potentially unlawful mass breach of the privacy of TikTok users, former users and non-users,” he told this masthead. Senator James
Paterson has called for an urgent probe by Australia’s information commissioner.
</item 98>

<item 99>
The UK just laid out new rules for the internet — it only gets harder from here (The Verge, 2023-11-09T00:01:00+00:00)
If users suspect that a site isn’t complying with the rules, Whitehead says there’ll be a route to complain directly to Ofcom. If a firm is found to be in
breach, Ofcom can levy fines of up to £18 million (around $22 million) or 10 percent of worldwide turnover — whichever is higher. Offending sites can even be
blocked in the UK.

Today’s consultation covers some of the Online Safety Act’s least contentious territory, like reducing the spread of content that was already illegal in the UK.
As Ofcom releases future updates, it will have to take on touchier subjects, like content that’s legal but harmful for children, underage access to pornography,
and protections for women and girls. Perhaps most controversially, it will need to interpret a section that critics have claimed could fundamentally undermine
end-to-end encryption in messaging apps.

The section in question allows Ofcom to require online platforms to use so-called “accredited technology” to detect CSAM.
</item 99>

<item 100>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
Commercial influence

While many of the questions directed at her over the 1.5-hour long hearing focused on the controversy that’s sprung up around the ad campaign, parliamentarians
also pressed the commissioner on a number of other issues — including concerns about the extent of commercial lobbying around the CSAM-scanning proposal.

This has been a topic of intense interest, especially following a report by investigative journalists published last month by BalkanInsight which looked at
close contacts between Johansson’s department and companies with CSAM-scanning and other child safety tools to sell.

One of the journalists involved in that investigation, Apostolis Fotiadis, had also been invited by the committee to participate in the exchange of views — and
he took the opportunity to defend their reporting from direct public attacks by Johansson.
</item 100>

<item 101>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
In interviews, Taylor delighted in revealing this was based on a true story.

"It was almost like this very strange, subtle clue to the media that they don't know everything that happened in that relationship, and I can have something
really major and traumatic happen to me and they don't know about it," she told NPR.

In her Rolling Stone cover story, Taylor said the crash actually occurred on a snowmobile "with an ex who lost control and wrecked it so badly that she saw her
life flash before her eyes".

That prompted speculation the track was also about Styles: The couple had gone skiing with Justin Bieber and Selena Gomez in late 2012.

The lyrics also reference their identical aeroplane necklaces and a December break-up, which ties in with the "Sad Taylor on a boat" meme.

But the singer steadfastly refuses to name names: "The fact that I've never confirmed who those songs are about makes me feel like there is still one card I'm
holding," she told GQ.
</item 101>

<item 102>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
Britney Spears and Justin Timberlake in 2002. Photograph: Tom Mihalek/AFP/Getty Images

When Timberlake tells the world that she cheated on him, she is all but emblazoned with a scarlet letter. While she knows she is powerless against that
narrative (“I don’t think Justin realised the power he had in shaming me. I don’t think he understands to this day”), him telling the world that they had a
sexual relationship was liberating. “To be honest with you, I liked that Justin said that,” she writes. “Why did my managers work so hard to claim I was some
kind of young-girl virgin even into my 20s? Whose business was it if I’d had sex or not?”

But she still couldn’t escape the cycle that Timberlake set in motion: she describes her 2004 Onyx Hotel tour in the aftermath as “too sexual, for a start.
</item 102>

<item 103>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
Image caption, Taylor was one of the main stage headliners at Radio 1's Big Weekend in 2015

7) I Wish You Would

One of Taylor's many 2am songs, I Wish You Would, is powered by a choppy, unrelenting guitar line that mimics her thoughts as they race uncontrollably in the
middle of the night.

She's pining for an ex, absent-mindedly driving down their street and wishing she'd never hung up the phone or broken things off.

But in real life, the story was reversed. Taylor told Rolling Stone the song was "about an ex who bought a house two blocks from hers"; while a hidden message
in the CD booklet said: "He drove past her street each night."

The mystery deepens.

8) Bad Blood

Bad Blood has the dubious distinction of taking last place in Rolling Stone's ranking of all 237 Taylor Swift songs.
</item 103>

<item 104>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
The “All Too Well” singer’s interview with Time marks her first time publicly speaking out about Kelce, who she’s been romantically linked to since this summer,
when the football tight end first confessed to attempting to give her his number.

While Swift has attended a few of Kelce’s games since their relationship started, he’s also gone on to support her career. In November, he made his way to
Buenos Aires, Argentina, to attend one of her Eras Tour shows. During the concert, Swift gave a shout-out to the Chiefs player when she changed her “Karma”
lyrics to reflect their relationship. “Karma is the guy on the Chiefs, coming straight home to me,” she sang, letting out a laugh as fans in the audience
screamed in response.

After the show, the “Style” singer was seen running into Kelce’s arms and kissing him, before he whisked her away backstage.
</item 104>

<item 105>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
Justin had embarrassed me publicly, so my rebuttal onstage was to kind of go there a little bit, too. But it was absolutely horrible.”

She has an immaculate sense of shade

Britney seems too pure of heart for active malice, but she has an immaculate way with a piercing characterisation. Timberlake’s band, ‘NSync, were big hip-hop
heads, she writes, and sometimes “tried too hard to fit in” with Black artists. When Timberlake spots Ginuwine at an event, he “got all excited and said, so
loud, ‘Oh yeah fo shiz, fo shiz! Ginuwiiiine! What’s up, homie!’”

Her account of being encouraged to abort their pregnancy at home, lest anyone see them going in and out of hospital, is horrifying. Britney, with no pain
relief, is writhing on the floor. Timberlake proves to be the last person you’d call in a crisis.
</item 105>

<item 106>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
Spears has previously been open about her co-parenting struggles with Federline. Last year, he claimed their children were keeping their distance from Spears,
who was embracing her newfound freedom following the end of her 13-year long conservatorship by posting several nude images on social media.

From marriage to divorce to co-parenting, here is a complete timeline of the drama between Britney Spears and Kevin Federline.

The “Toxic” singer and the former backup dancer began their whirlwind romance back in 2004, when Federline worked as a backup dancer for Justin Timberlake.
Federline recalled his first meeting with Spears to People back in 2008.

“I met her at a club in Hollywood, Joseph’s. Our eyes met and that was it. We just hit it off right away,” he said. “I learned real fast how much of a whirlwind
the press and everything was.”
</item 106>

<item 107>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
Here's a look at how it all started and where it has gone since:

June 29: Kelce makes friendship bracelets for fellow TEs

Is this where it all begin? Kelce made a friendship bracelet to give to the newcomers at a camp for NFL tight ends. He said he was "taking a page out of Taylor
Swift's book."

July 26: Kelce makes friendship bracelet for Swift

"So make the friendship bracelets, take the moment and taste it." - You're On Your Own Kid

Kelce announced that he went to Swift's highly anticipated concert, but said he did not have the chance to meet the 12-time Grammy winner.
</item 107>

<item 108>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
At the time, her representative also confirmed to People: “Yes, she’s single.”

The news of the breakup came asTMZ alleged that Lucado had cheated on Spears, with claims that her father had purchased a video of the infidelity incident. The
publication later alleged that Lucado denied the cheating allegations, with claims that he was seeing the other woman while he and Spears were broken up.

Despite their seemingly rocky history, Lucado showed his support for his ex in a 2016 interview with theNew York Times about her conservatorship. Speaking to
the publication, he said: “If anyone knew the real Britney, they would know that she would rather be remembered for being the great mother she is rather than
the artist she is.”

The publication also noted that Lucado denied the infidelity claims from Spears’ father, before he added: “And if anyone could see her interactions with her
kids, they would know that there is no need for a conservatorship over Britney’s personal life.”
</item 108>

<item 109>
The Crown: What is fact and what is fiction on season 6? (The Independent - Life and Style, 2023-11-17T19:32:16+00:00)
Recalling their discussion to the Queen, Blair says that Diana feels she “still has a lot to offer the country as a public servant”. He says that she had asked
if there was a way to work with the government on “a more formal basis” and that any “official role” would be appreciated.

Bertie Carvel as Blair (Netflix)

Following Diana’s death, Downing Street confirmed that Diana had visited Blair at Chequers with her son a few weeks before, where they discussed a special role
for her as an overseas “ambassador” for Britain. Diana told a journalist at the time that the prime minister had recognised her skills and asked her to
undertake “missions” abroad for Britain.

Queen Elizabeth’s reluctance to accept Camilla

As The Crown season six begins, Charles is frustrated at the public for demonising Camilla long after his split from Diana.
</item 109>

<item 110>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
Justin Timberlake: 1998 to 2002

(Getty Images)

Spears’ first highly public relationship was with her co-star in the Mickey Mouse Club, Justin Timberlake. The pair made many appearances together while dating,
including the iconic moment Spears and Timberlake wore matching, all-denim outfits to the American Music Awards in 2001.

They broke up in 2002, shortly after Timberlake and his boy band NSYNC released their hit tune, “Cry Me a River”. At the time, the music video for the song –
which featured a woman with blonde hair - sparked rumours that he and Spears broke up because she allegedly cheated on him.

Although the former couple never acknowledged the breakup rumours, the 2021 Framing Britney documentary addressed some of the public scrutiny that Spears faced
during the 2000s. Following the documentary’s release, Timberlake came under criticism for the way he acted following his breakup with Spears.
</item 110>

<item 111>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
A newly unredacted version of the multi-state lawsuit against Meta alleges a troubling pattern of deception and minimization in how the company handles kids
under 13 on its platforms. Internal documents appear to show that the company’s approach to this ostensibly forbidden demographic is far more laissez-faire than
it has publicly claimed.

The lawsuit, filed last month, alleges a wide spread of damaging practices at the company relating to the health and well-being of younger people using it. From
body image to bullying, privacy invasion to engagement maximization, all the purported evils of social media are laid at Meta’s door — perhaps rightly, but it
also gives the appearance of a lack of focus.

In one respect at least, however, the documentation obtained by the attorneys general of 42 states is quite specific, “and it is damning,” as AG Rob Bonta of
California put it. That is in paragraphs 642 through 835, which mostly document violations of the Children’s Online Privacy Protection Act, or COPPA.
</item 111>

<item 112>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
It’s difficult to extrapolate from the 2015 and 2020 numbers to today’s (which, as we have seen from the evidence presented here, will almost certainly not be
the whole story), but Bonta noted that the large figures are presented for impact, not as legal justification.

“The basic premise remains that their social media platforms are used by millions of children under 13. Whether it’s 30 percent, or 20 or 10 percent… any child,
it’s illegal,” he said. “If they were doing it at any time, it violated the law at that time. And we are not confident that they have changed their ways.”

An internal presentation called “2017 Teens Strategic Focus” appears to specifically target kids under 13, noting that children use tablets as early as 3 or 4,
and “Social identity is an Unmet need Ages 5-11.”
</item 112>

<item 113>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
They made their relationship Instagram official in 2017 and went on to support each other through different milestones - including the 29th annual GLAAD Media
Awards, where Spears accepted the Vanguard Award for her work promoting equality and acceptance.

In April 2022, Spears announced she was pregnant with her and Asghari’s first child together, and her third child. However, the following month, she said in a
statement posted to Instagram that she had suffered a miscarriage. The couple wrote: “We have lost our miracle baby.”

That June, they held their lavish nuptials at her home in California with a star-studded guest list, which included Selena Gomez, Paris Hilton, Drew Barrymore,
and Donatella Versace - who designed Spears’ wedding dress.

In August, months after Asghari shut down speculation about getting a divorce, TMZ claimed that he had confronted Spears about rumours she cheated on him.
</item 113>

<item 114>
Young Taylor Swift fans go viral for struggling to open the star's CD: 'Making me laugh' (FOX News - Lifestyle, 2023-11-11T10:00:36+00:00)
She actually saw me and liked it. It’s crazy."

THE TAYLOR SWIFT OBSESSION: PSYCHOLOGIST WEIGHS IN ON WHY FANS WORSHIP CELEBRITIES

In a second video, the girls were captured using the CD player, which proved to be slightly easier to figure out.

All three "Swifties" can be heard "oohing" and "aahing" as they learn how to open the disc player.

"Whoa! That was fancy, guys. This is a fancy one," one of the girls can be heard saying in the TikTok video.

TAYLOR SWIFT'S EXES: BABY NAMES INSPIRED BY THE SINGER'S FORMER FLAMES REVEALED

The Gen Zers captured the attention of viewers online who could not help but comment on the viral moment — and the overwhelming response was "I feel old."

But it was the comment from the A-list singer that really got the girls' attention.
</item 114>

<item 115>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“I think everybody is just, like, overwhelmed,” the Chiefs tight end replied.

“Take away your feelings for Taylor,” Jason added. “What is your honest opinion on how the NFL is treating celebrities at the games?”

Seemingly beating around the bush, Kelce remarked: “I think it brings a little more to the atmosphere, it brings a little bit more to what you’re watching. But
at the same time, I think...”

Before his younger brother could continue his thought, the Philadelphia Eagles player chimed in: “They’re overdoing it.”

“They’re overdoing it a little bit, for sure,” Kelce agreed. “Especially my situation. I think they’re just trying to have fun with it.”

While sports lovers may not be too pleased with the NFL’s focus on Swift, the football league’s supposed obsession with ongoing Swift and Kelce dating rumours
has paid off in terms of ratings.
</item 115>

<item 116>
The Crown: What is fact and what is fiction on season 6? (The Independent - Life and Style, 2023-11-17T19:32:16+00:00)
She then poses for them in her swimsuit, but complains in a later episode that they can “never relax” with the press “constantly” around.

Diana (Debicki) on the Fayed yacht (Daniel Escale/Netflix)

Former Vanity Fair editor Tina Brown, who wrote the controversial 2007 book Diana Chronicles, claimed that Diana would often tip off the press and “ couldn’t
resist giving them the images they wanted”, including on the boat. Photographer Daniel Pirrie, who ended up selling the photo of the kiss, claimed that Diana
herself invited him to photograph her on holiday with Dodi in France that summer. “She told me she’d be on the yacht somewhere in the Mediterranean,” he told
The Daily Mail in 2013. “She let me know she was going to be on a tender going out to the yacht. I think overall, she was happy with all the pictures taken that
summer… I knew that Diana had wanted [the kiss photo] to be taken.”
</item 116>

<item 117>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
We will see what happens in the near future."

Sept. 22: Another bracelet

"Lately [he's] been dressing for revenge." - Vigilante Sh--

Kelce was spotted at his nonprofit charity event wearing a bracelet that says "Vigilante Sh--," the name of one of Swift's songs.

Sept. 24: Swift attends Chiefs game

"Dating the boy on the football team." - Fifteen

Swift took Kelce up on his offer and attended the Chiefs' Week 3 game against the Chicago Bears. Swift was dressed on theme and was watching intently, cheering
and even chest bumping someone during big plays. She was especially thrilled to see Kelce get in the end zone, a three-yard catch that put the Chiefs up 41-0.
Kansas City went on to win 41-10 to improve to 2-1.

Sept. 24: Swift mingles with Donna Kelce



"Talkin' over a football team."
</item 117>

<item 118>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
Image source, Universal Music Group Image caption, The Bad Blood video featured an all-star "squad" of Taylor's female friends, including Cara Delevigne, Gigi
Hadid, Cindy Crawford and many more

9) Wildest Dreams

Growing up means letting go of youthful optimism, and Swift confronts that notion several times on 1989.

On one hand, she's developed an ability to laugh off her critics; on the other, she seems increasingly jaded about love.

Here, she's imagining the end of a relationship before it's truly begun. When it all goes wrong, she asks her partner, "Say you'll remember me / Standing in a
nice dress / Staring at the sunset."

"The way I used to approach relationships was very idealistic," she told Rolling Stone. "I used to go into them thinking, 'Maybe this is the one - we'll get
married and have a family, this could be forever'.
</item 118>

<item 119>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
I also want to point out that Ice Spice is a strong woman, and you’ll notice that she has aligned herself with other strong women. [Ice Spice also signed to
Universal Music Publishing Group via UMPG’s Chairman and CEO, and close Jubelirer colleague, Jody Gerson.]

As you noted, Ice Spice is well on her way to becoming a household name, especially in the US; what have been the key ingredients in widening her audience from
Munch to now?

Here’s the thing about Ice Spice – her look, her flow, her lyrics, and the collaboration choices she’s made: Taylor Swift, Nikki Minaj, PinkPantheress — are all
of paramount importance in her success. She knows precisely who she is and what is right for her to do – and not do.
</item 119>

<item 120>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
"Yeah, my personal life -- that's not so personal. I did this to myself Jason, I know this. What's real is that you know it is my personal life. ... She's not
in the media as much as I am doing this show every single week."

Sept. 27: Jerry Jones comments on the Swift effect

Swift is getting the owners talking, too.

"It is hard to move that needle dramatically on a great feeling, a great attraction in the NFL," Jones said Wednesday on 105.3FM The Fan in Dallas. "We get a
lot of eye balls. She blew it off the charts. It is amazing. It makes you smile. But it just shows the depth of her following, especially with her core
constituency. We all, I think, felt the same way when she's sitting up there with [Travis Kelce's] mom and she's going nuts when he's playing and those hearts
are popping out everywhere.
</item 120>

<item 121>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
It’s posting selfies – either nude or clothed – on Instagram. Some people don’t understand the latter, she writes, “but I think if they’d been photographed by
other people thousands of times, prodded and posed for other people’s approval, they’d understand that I get a lot of joy from posing the way I feel sexy and
taking my own picture, doing whatever I want with it.”

Her ‘virginity’ was a prison

Britney was actively marketed as a virgin, a repulsive, archaic premise that made the 16-year-old’s inevitable sexuality into a kind of timebomb. In fact, she
writes happily, she first slept with her older brother’s best friend when she was 14. Yet the fixation on her “purity” took “the focus off me as a musician and
a performer”, she writes. “All some reporters could think of to ask me was whether or not my breasts were real (they were, actually) and whether or not my hymen
was intact.”
</item 121>

<item 122>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
And it isn’t because leadership wasn’t aware.

That same year, 2018, CEO Mark Zuckerberg received a report that there were approximately 4 million people under 13 on Instagram in 2015, which amounted to
about a third of all 10-12-year-olds in the U.S., they estimated. Those numbers are obviously dated, but even so they are surprising. Meta has never, to our
knowledge, admitted to having such enormous numbers and proportions of under-13 users on its platforms.

Not externally, at least. Internally, the numbers appear to be well documented. For instance, as the lawsuit alleges:

Meta possesses data from 2020 indicating that, out of 3,989 children surveyed, 31% of child respondents aged 6-9 and 44% of child respondents aged 10 to
12-years-old had used Facebook.
</item 122>

<item 123>
Travis Kelce faces backlash after comments about ‘finding a breeder’ resurface amid Taylor Swift romance (The Independent - Life and Style,
2023-10-30T20:56:51+00:00)
“I placed my hand on the gentleman’s back to let him know I was behind him. If I would have pushed him, he probably would have turned around and tased me,” he
said.

The Independent has contacted representatives for Taylor Swift and Travis Kelce for contact.
</item 123>

<item 124>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
During an exchange of views with the European Parliament’s civil rights, justice and home affairs (LIBE) committee this afternoon, Johansson admitted the EU’s
executive is investigating the matter.

Initially she had sought to dismiss criticism over the legality of the microtargeting — claiming in a tweet earlier this month (embedded below) that the
campaign was “100%” legal.

Asked by the LIBE committee about the discrepancy between her tweet and the existence of an investigation Johansson said she had been given “new information”
related to DSA compliance that merited looking into.

As my services have been directly accused of illegal acts👇 I think it is import I step in:

1. @EUHomeAffairs have followed the guidelines & the law 100%

2. The promotion of our proposal is standard normal practice

3.
</item 124>

<item 125>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
For example, will the survey go to under 13 year olds? Since everyone needs to be at least 13 years old before they create an account, we want to be careful
about sharing findings that come back and point to under 13 year olds being bullied on the platform.”

In 2021, another, studying “child-adult sexual-related content/behavior/interactions” (!) said she was “not includ[ing] younger kids (10-12 yos) in this
research” even though there “are definitely kids this age on IG,” because she was “concerned about risks of disclosure since they aren’t supposed to be on IG at
all.”

Also in 2021, Meta instructed a third-party research company conducting a survey of preteens to remove any information indicating a survey subject was on
Instagram, so the “company won’t be made aware of under 13.”
</item 125>

<item 126>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
No-one, it turns out.

The song is thematically similar to Blank Space, commenting on the media's portrayal of Taylor's relationships: "But if I'm all dressed up / They might as well
be lookin' at us / And if they call me a slut / You know it might be worth it for once."

The best of the new tracks is Is It Over Now. An angrier take on 1989's philosophical break-up songs, it calls back to the Harry Styles snowmobile incident (see
also, Out Of The Woods) then, deliciously, references the "Sad Taylor Boat" meme - a photo of Taylor fleeing a vacation alone after the couple split up.

She goes on to call an ex a "lying traitor", accuses them of parading their new relationships in public, and noting that every new girlfriend looks like her.

"If she's got blue eyes, I will surmise that you'll probably date her."
</item 126>

<item 127>
Taylor Swift has already sold over $100 million of tickets for her concert movie. Theaters nationwide brace for impact (Fortune, 2023-10-10T20:11:16+00:00)
The pop star’s apparent relationship with Kansas City Chiefs tight end Travis Kelce has only further brightened the spotlight on the movie. According to ad
tracking firm iSpot, TV ads for the film ran only a few dozen times as of Oct. 6, including several spots during NFL broadcasts. (A Marvel movie, by comparison,
might run several thousand TV commercials.)

Ticket sales will be split 43% with theaters and 57% shared by Swift and AMC — with the lion’s share of that going to Swift. The film will play exclusively in
theaters for at least 13 weeks — longer than many Hollywood releases do now. AMC CEO Adam Aron has called the deal “a coup for AMC” on social media.

Both AMC and representatives for Swift declined to discuss the film’s release.

After a premiere in Los Angeles on Wednesday, there won’t be any advance screenings until the movie begins playing at 6 p.m. local time Friday.
</item 127>

<item 128>
Taylor Swift has already sold over $100 million of tickets for her concert movie. Theaters nationwide brace for impact (Fortune, 2023-10-10T20:11:16+00:00)
Movie theaters are increasingly not just a marquee of movie showtimes but a big-screen stage for a variety of visual media. BTS earlier this year released a
concert film, with higher ticket prices and limited showtimes. The Metropolitan Opera has for years done popular live broadcasts in theaters.

Few acts can do what Swift and Beyoncé can. Their expected success is unlikely to be replicated. But “The Eras Tour” could be the start of an expansion of what,
exactly, a movie theater can be. Think the Sphere, only much cheaper and in most towns.

“You could say we’re in the movie business, but really we’re in the getting-together-with-other-people business,” says Marcus. “The more we do of it, the more
the customers will think about it and the more talent will go: This is something I could do.”

Swift’s camp was motivated to get the film out even as her stadium tour continues internationally.
</item 128>

<item 129>
Young Taylor Swift fans go viral for struggling to open the star's CD: 'Making me laugh' (FOX News - Lifestyle, 2023-11-11T10:00:36+00:00)
A young group of "Swifties" have gone viral after a video showing their attempts to open a "1989 (Taylor's Version)" compact disc (CD) was uploaded to TikTok —
and the megastar herself responded.

The 11- and 12-year-olds came together to give their friend Annika the newly released Taylor Swift CD in hopes of cheering up the friend after she broke her
wrist during soccer practice, mom Shannon Schmidt told Fox News Digital.

"The girls knew what a CD was, but we had to borrow Grandma and Grandpa’s CD player to let them fully experience it," Schmidt shared.

COUPLE'S VIRAL 'TAYLOR SWIFT JAR' HAS WIFE PAYING A QUARTER WHENEVER SHE MENTIONS THE STAR

The video captures the comical moment the three sixth and seventh graders attempted to open the CD.
</item 129>

<item 130>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
The decision came after one of the singer’s fans, 23-year-old Ana Clara Benevides, died from a cardiac arrest during Swift’s first performance in the country.
Swift explained to Time that “part of my identity as a human” is putting on a show for her fans, no matter the circumstances. “I know I’m going on that stage
whether I’m sick, injured, heartbroken, uncomfortable, or stressed,” she said. “That’s part of my identity as a human being now. If someone buys a ticket to my
show, I’m going to play it unless we have some sort of force majeure.”

Perhaps it was her decision to re-record her music catalogue that catapulted Swift into such success. When music mogul Scooter Braun aquired Swift’s longtime
label, Big Machine Records, in 2019, he also gained the rights to the master recordings of Swift’s first six studio albums. In November 2020, Braun sold the
masters to an investment fund in a deal that was believed to be over $300 million.
</item 130>

<item 131>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
This is where Bellshaw began to press on how exactly Apple decided Google had the best product. She asked Cue if Apple believes user privacy is important, to
which he said, “Absolutely.” Then, she showed a series of emails and slides in which Cue and Apple railed against Google’s privacy policies. Cue readily agreed.
“We’ve always thought we had better privacy than Google,” he told Bellshaw. He said that one provision of the ISA with Google was that Google had to allow
people to search without logging in and that Apple has done things in Safari and around its platforms to make it harder for Google or anyone else to track
users.

Bellshaw never quite said it, but the DOJ’s implication seemed to be that, essentially, Google is a privacy menace anathema to everything Apple believes is
important to its users, but Apple gives it a central place in its platform because Google pays it so handsomely. Bellshaw asked Cue to review some of Apple’s
financial filings.
</item 131>

<item 132>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
But that's for another article..

17-21) Tracks from the vault

In 2014, Taylor said she had recorded more than 100 songs for 1989 - so the relative scarcity of vault tracks is intriguing.

Whereas previous re-recordings have featured full discs of bonus material, this album gets just five new additions: Slut!, Say Don't Go, Now That We Don't Talk,
Suburban Legends and Is It Over Now?

As a whole, they feel like dry runs for the songs that made the cut. The melodies aren't as crisp, the lyrics aren't as sharp. Suburban Legends has a
particularly clunky line about letting a partner's indiscretions slide "like a hose on a slippery plastic summer".

Slut! has piqued fans' interest for its title alone - who might she be talking about? No-one, it turns out.
</item 132>

<item 133>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
All proceeds from the track are donated to New York City's Public Schools.

Image source, Getty Images Image caption, The original version of 1989 won three Grammy Awards, including Album of the Year

2) Blank Space

Pretty much the perfect Taylor Swift song, Blank Space takes every horrible rumour that was being spread about her love life, and amplifies it with satirical
relish.

"In the last couple of years the media have had a wonderful fixation on painting me as the psycho serial dater girl," she told the Grammy Museum. "Every article
was like, 'Here's Taylor Swift standing near some guy. WATCH OUT GUY!'

"My first reaction was to be like, 'That's a bummer. This isn't fun for me'.
</item 133>

<item 134>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
Charlie Ebersol: 2014 to 2015

Spears and Charlie Ebersol, who is known as the co-founder of Tempus Ex Machina and The Company, started dating in 2014. While their relationship was fairly low
profile, Spears previously opened up about why she was drawn to Ebersol in the first place.

“There was something about him that made me feel really peaceful and at ease. And he was really hot, too. Adorably hot,” she told People at the time.

They officially broke up in June 2015 after eight months of dating.

Sam Asghari: 2016 to 2023

(Getty Images)

The pair first met in 2016 when Asghari was cast as Spears’ love interest in the music video for her song, “Slumber Party”, from her 2016 album Glory.
</item 134>

<item 135>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
“If the idea of my being in that place was to heal, that was not the effect.”

She’s not scared of anything after that experience, she writes, “but it doesn’t make me feel strong; it makes me sad. I shouldn’t be this strong.”

#FreeBritney protesters in 2021. Photograph: Étienne Laurent/EPA

A nurse shows Britney the blossoming fan movement that is spreading awareness of its suspicions that all is not right with her conservatorship. Come June 2021,
she calls 911 to report her father for conservatorship abuse days before a probate court hearing on the arrangement. “My voice had been used for me and against
me so many times that I was afraid nobody would recognise it now if I spoke freely,” she writes. When she is granted her freedom in November 2021, she says she
feels shock, relief, elation, sadness and joy.
</item 135>

<item 136>
Young Taylor Swift fans go viral for struggling to open the star's CD: 'Making me laugh' (FOX News - Lifestyle, 2023-11-11T10:00:36+00:00)
But it was the comment from the A-list singer that really got the girls' attention.

Swift liked and commented on the viral TikTok saying, "Wait, this is amazing."

"That was the best surprise ever — my year is made," Henslee told Fox News Digital in reference to Swift's comment.

TAYLOR SWIFT QUIZ! HOW WELL DO YOU KNOW THE FAMOUS POP MUSICIAN?

The girls usually can be found listening to Swift while making her popular friendship bracelets or playing soccer with one another.

"Her like/comment is something the girls and this Swiftie mama will always remember," Tia commented.

This isn't the first time a young person went viral for trying to open a CD.

In May, Fox News Digital reported on a mom who showed her 10-year-old daughter's struggle as she attempted to pop a "Now That's What I Call Music! 21" CD
(2006).

CDs were first introduced in 1982, according to the tech company Philips' website.
</item 136>

<item 137>
When pop culture and sport collide: A timeline of Taylor Swift’s NFL takeover (The Age, 2023-09-26T05:26:05+00:00)
Unfortunately, the bracelet never made it to her wrist or his digits to her phone.

“I was disappointed that she doesn’t talk before or after her shows because she has to save her voice for the 44 songs she sings,” he said. “She doesn’t meet
anybody, or at least she didn’t want to meet me, so I took it personal[sic].” At this point, it seems like any attraction between the two was one-sided. Kelce’s
attempts to make proper contact with Swift at the show ultimately failed. Was she just not that into him? But Kelce, exhibiting the tenacity typical of a
professional sportsman, remained determined to get her attention. Wildest Beards The Kelce brothers couldn’t stop talking about Swift, even though she’d left
Travis hanging at the concert. Swift’s name began popping up everywhere on the podcast, including during conversations about... facial hair?
</item 137>

<item 138>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
"If she's got blue eyes, I will surmise that you'll probably date her."

The fact that all the new songs were co-written and produced by Jack Antonoff suggests there may have been rights issues over the tracks she wrote with Max
Martin - who has not been involved with the new re-recordings.

That means the vault tracks are all bathed in the dreamy, soft-focus atmospherics of Out Of The Woods, rather than the upfront pop of Shake It Off.

Speaking in 2015, Taylor admitted she'd been brutal about pruning songs from 1989's original tracklist.

"There were so many songs I wrote for this album that were really good, but if I felt in any way that they would have belonged on my last album, Red, they got
cut," she told New York radio's The Todd Show in the Morning.

"There are really, really good songs on the cutting room floor because they weren't innovative enough or new enough.
</item 138>

<item 139>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
“U.S. states are passing a patchwork of different laws, many of which require teens (of varying ages) to get their parent’s approval to use certain apps, and
for everyone to verify their age to access them,” she wrote. “Teens move interchangeably between many websites and apps, and social media laws that hold
different platforms to different standards in different states will mean teens are inconsistently protected,” Davis said.

Meta’s proposed “better way” of requiring parents to manage a teen’s app downloads pushes the burden back to the app stores and to parents, who often today do
not monitor or manage their teens’ smartphone use. But while it’s true that the app stores and smartphone makers would know the ages of their users, requiring
parents to approve apps is the equivalent of overriding parental discretion and choice.

Other entertainment ratings — like those for TV, movies or video games — are meant to be guidelines for parents, not laws. Meta’s position that apps are somehow
different, then, is a fairly extreme position to take.
</item 139>

<item 140>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
Given her reliance on pointing to the existence of a wider EU legal framework doing the heavy lifting and protecting Europeans’ fundamental rights as a strategy
to assuage critics, and given she’s also invoking respect for the rule of law as a buttress against the risk of content-scanning mission creep, it’s doubly
relevant that the Commission now finds itself in a bind — forced to investigate whether its own officials ignored legal requirements in a bid to covertly sweep
past critics.
</item 140>

<item 141>
When pop culture and sport collide: A timeline of Taylor Swift’s NFL takeover (The Age, 2023-09-26T05:26:05+00:00)
Could they have been driving off into the sunset? Of course, none of this actually confirms Swift and Kelce are actually dating. But regardless of whether it’s
a friendship or a romantic relationship, it has sent shockwaves through two massive cultural franchises, expanding the NFL’s audience into uncharted territory.
It’s a cultural pairing on par with – and perhaps even bigger than – Kim Kardashian and Kanye West.
</item 141>

<item 142>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
21: Kelce sends Swift an invite

"So inviting, I almost jump in." - Gold Rush

While on the Pat McAfee show, Kelce discussed the rumors and sounded somehow surprised people are talking about it.

"It is hilarious how much traction this has actually got," he said of all the talk. "It's like that old game in school called telephone where everybody is just
whispering in each others ear, just hearing some random stuff. Especially when you got Jason Kelce on live television telling people just both sides."

He then admitted that he invited Swift to one of his games, joking that they would compete to see who put on the bigger show at Arrowhead Stadium, home of the
Chiefs.

"I threw it out there, I threw the ball in her court and I told her you know, I've seen you rock the stage in Arrowhead you might have to come see me rock the
stage in Arrowhead and see which one is a little more lit. We will see what happens in the near future."
</item 142>

<item 143>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
Later that year, external researchers provided Meta with information that “of children ages 9-12, 45% used Facebook and 40% used Instagram daily.”

During an internal 2021 study on youth in social media described in the suit, they first asked parents if their kids are on Meta platforms and removed them from
the study if so. But one researcher asked, “What happens to kids who slip through the screener and then say they are on IG during the interviews?” Instagram
Head of Public Policy Karina Newton responded, “we’re not collecting user names right?” In other words, what happens is nothing.

As the lawsuit puts it:

Even when Meta learns of specific children on Instagram through interviews with the children, Meta takes the position that it still lacks actual knowledge of
that it is collecting personal information from an under-13 user because it does not collect user names while conducting these interviews.
</item 143>

<item 144>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
They’re stars, for sure. But in both the case of Universal Music Group and Warner Music Group, they’re – currently anyway – not the biggest megastars on either
company’s books.

You might not expect, at this early stage, for the likes of UMG to put forward Drake, Taylor Swift, or The Beatles – or for WMG to put forward Ed Sheeran or Dua
Lipa – to be guinea pigs in any early AI music experiments, even if they’re run by ‘friends’ of the music industry like YouTube.

You might, then, also understandably wonder if there have been significant licensing payments made by YouTube to UMG and WMG for the right to play with the AI
vocals of artists who have signed off on ‘Dream Track’ thus far. And, if so, if these payments are being placed against any as-yet-unrecouped advances that some
of these artists may have on their label accounts.
</item 144>

<item 145>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
However, during an interview with Entertainment Tonight at the time, the actor specified that he and the singer were just friends.

“She’s just a mate,” Farrell told the outlet, as reported by People in 2003. “Seriously, we just met a week ago, [we’re] having a laugh.”

Jason Alexander: 2004

Jason Alexander was Spears’ first husband, tying the knot at a wedding chapel in Las Vegas in 2004. However, only 55 hours after the nuptials, they annulled the
marriage.

In 2022, Alexander made headlines when he tried to attend Spears’ wedding to Asghari, as could be heard saying in a video that he was going to crash the
nuptials. “She’s my first wife, my only wife,” Alexander reportedly told security. “I’m her first husband, I’m here to crash the wedding.”
</item 145>

<item 146>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
She specified that she isn’t trying to hide her relationship from the public eye.

“When you say a relationship is public, that means I’m going to see him do what he loves, we’re showing up for each other, other people are there and we don’t
care,” she said. “The opposite of that is you have to go to an extreme amount of effort to make sure no one knows that you’re seeing someone. And we’re just
proud of each other.”

During the interview with Time, the Grammy winner addressed how her appearances at Kelce’s games are heavily publicised. So far, she’s attended five of Kelce’s
games, including one on 3 December, and she’s often seated in the Kelce family suite during the events.

“There’s a camera, like, a half-mile away, and you don’t know where it is, and you have no idea when the camera is putting you in the broadcast, so I don’t know
if I’m being shown 17 times or once,” she said.
</item 146>

<item 147>
Beyoncé tops box office with $21 million debut for concert film ‘Renaissance’ (Fortune, 2023-12-03T19:51:02+00:00)
Both Beyoncé and Swift chose to partner with AMC Theatres to distribute their films, as opposed to a traditional studio. Both superstars have been supportive of
one another, making splashy appearances at the other’s premieres. Both had previously released films on Netflix (“Miss Americana” and “Homecoming”). And both
are reported to be receiving at least 50% of ticket sales.

Movie tickets to the show were more expensive than average, around $23.32 versus Swift’s $20.78, according to data firm EntTelligence.

Critics and audiences gave “Renaissance” glowing reviews – it’s sitting at 100% on Rotten Tomatoes and got a coveted A+ CinemaScore from opening weekend
audiences who were polled. EntTelligence also estimates that the audience, around 900,000 strong, skewed a little older than Swift’s.

“To have two concert films topping the chart in a single year is pretty unprecedented,” Dergarabedian said.
</item 147>

<item 148>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
Her life under the conservatorship is a horror story

It feels fitting that The Woman in Me is being released a week before Halloween. No matter how much we already know about the 13 years that Britney lived under
a conservatorship, her recounting of its imposition, life under it and her inability to escape it is nothing short of a horror story. It is appalling, like
something out of a Victorian novel, not the very real experiences of a thirtysomething in the last decade.

When she fears that Federline is going to take away access to her kids, she locks herself in a bathroom with one of her sons. “Before I knew what was happening,
a Swat team in black suits burst through the bathroom door as if I’d hurt someone,” she writes, and she is subject to a forced hospital hold. Soon after, her
mother invites her to her beach house because “the cops are after you”. When she arrives, so does another Swat team.
</item 148>

<item 149>
When pop culture and sport collide: A timeline of Taylor Swift’s NFL takeover (The Age, 2023-09-26T05:26:05+00:00)
This was the first, albeit tentative, confirmation from the media rather than from amateur Swiftie sleuths on social media. So, it was only a matter of time
before it entered the cultural zeitgeist. Blank Space Which it did, very quickly. On September 17, Kelce scored a touchdown against the Jaguars, triggering CBS
announcer Ian Eagle to reference Swift’s 2014 hit, Blank Space.

“Kelce finds a blank space for the score,” Eagle said, poking fun at Kelce’s newfound Swiftie status. And Eagle wasn’t the only one, with NFL Network’s Rich
Eisen including a slew of lyric references during a preshow, including “shake it off”, “anti-hero” and “all too well”. Kelce even acknowledged the
tongue-in-cheek banter, commenting on a montage video of the preshow that Eisen posted to Instagram. “Well played Rich … Well played,” he wrote. Suddenly,
football fans and Swifties were living through this surprising collision.
</item 149>

<item 150>
Subtle as a sledgehammer, a pop icon returns (The Age, 2023-11-30T18:30:00+00:00)
It had at least one could’ve been smash – the spiky What Would You Do? – but, fairly listless despite her swaggering delivery, it failed to ignite with either
mainstream audiences or pop aesthetes. But then, this past August, Greedy happened. Used in a video by popular TikToker Tube Girl and then in countless
hair-flip transition clips, the song went viral, eventually amassing over 320 million streams globally, topping charts internationally, and becoming McRae’s
proper breakthrough and a rare reintroduction. It even landed her a slot on Saturday Night Live, that pop superstar rite-of-passage, and sold out shows for her
upcoming Australian tour next November. That Greedy’s the thing that’s pushed McRae to the next level is somewhat confounding. Is it even a good song? It’s not
particularly memorable, and McRae’s debut had better tracks that slipped listeners by.
</item 150>

<item 151>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Travis Kelce believes the National Football League’s coverage of his rumoured girlfriend Taylor Swift is a bit too much.

Following his game against the New York Jets on 1 October, the 33-year-old Kansas City Chiefs tight end opened up about the NFL broadcast on the most recent
episode of his podcast, New Heights with Jason and Travis Kelce.
</item 151>

<item 152>
Travis Kelce faces backlash after comments about ‘finding a breeder’ resurface amid Taylor Swift romance (The Independent - Life and Style,
2023-10-30T20:56:51+00:00)
“Well I know for DAMN SURE that s*** about ‘having kids within the next year’ is NOT coming from Taylor’s side,” one claimed. “She’s got the Eras Tour booked
all through next year, and she’d rather die than cancel a show. But we do know who’s been public about looking for a ‘BREEDER.’”

The comments about Travis and Swift’s romance came days after they seemingly confirmed their relationship. On 22 October, Swift made her return to Arrowhead
Stadium to watch as the Kansas City Chiefs won their game against the Los Angeles Chargers. The occasion marked Swift’s fourth time attending one of Kelce’s
games, amid ongoing reports that they are dating.

Following the event, Chariah Gordon, the partner of Kelce’s teammate Mecole Hardman Jr, took to Instagram to share a snap of the singer and NFL player’s sweet
PDA moment. In the picture, Swift could be seen standing next to Kelce, reaching to kiss his cheek.
</item 152>

<item 153>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
"Any song [on 1989] that is touching on a relationship issue is looking back on it, and discussing what I learned, rather than you did this and now I feel this
way," she told Radio 1. "There aren't any accusations made. There aren't any outright diss tracks."

Originally a deluxe edition bonus track, Wonderland doesn't add anything new or insightful to the mix.

Even Taylor agrees it's a minor entry in her songbook: To date, she's only played it seven times in concert.

15) You Are In Love

A gently-sung romance, this was inspired by Taylor observing her producer Jack Antonoff and his then-girlfriend, Lena Dunham.

"I remember thinking [the backing track] sounded so much like the sound of actual love, true love. Like, through thick and thin, sickness and health love," she
told MTV.
</item 153>

<item 154>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
Singer Taylor Swift has a blank space, and she's writing Travis Kelce's name. There were rumors the two were dating for weeks, and those talks only intensified
with swift attending five Chiefs games so far this season, including Sunday's game agains the Chargers.

The Era's Tour singer was seen chatting with the tight end's mom, Donna Kelce, and cheering emphatically when No. 87 scored a touchdown in the first game she
attended last month. Last week, she was in attendance to watch the Chiefs as they defeated the Denver Broncos in Week 6 on "Thursday Night Football."

She is once again at Arrowhead Stadium, this time to watch the Chiefs take on another AFC West opponent, the Los Angeles Chargers.

For those wondering how this apparent relationship came to be, wonder no longer. We have created an extensive timeline of the high-profile couple that is
currently the talk of the league, and even added some Swift lyrics to go along with some of the highlights.
</item 154>

<item 155>
What’s at stake in the Supreme Court’s landmark social media case (TechCrunch, 2023-10-04T20:07:42+00:00)
What does this have to do with the First Amendment?

The case revolves around First Amendment rights — but, counterintuitively, it’s the rights of social media companies that are in question, not the rights of
their users.

“The question here is: Do social media companies have a First Amendment protected right to exercise what you might call editorial judgment?”

“These cases are about the First Amendment and how the First Amendment applies to social media companies. And then more specifically, what the First Amendment
has to say about content moderation, which is obviously a subset, although a really big and important subset of what social media companies do,” Barrett said.

“The question here is: Do social media companies have a First Amendment protected right to exercise what you might call editorial judgment — or what you also
might call content moderation — in sorting out what expression does and does not appear on the platforms that they own? So it’s just not clear right now what
precisely the First Amendment says about that question.”

Are the Texas and Florida laws identical?
</item 155>

<item 156>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
The conservatorship stripped me of my womanhood, made me into a child.” It’s hard to explain, she says, “how quickly I could vacillate between being a little
girl and being a teenager and being a woman, because of the way they had robbed me of my freedom … They wanted me to be wild onstage, the way they told me to
be, and to be a robot the rest of the time.”

Music seems to have become an afterthought

Early on, Britney writes, she loved making music. She told the producer Max Martin that she wanted to sound more R&B than straight pop; she listened to Tainted
Love the night before recording Baby, One More Time and stayed up late so that she would sound as gravelly and “fried” as Marc Almond. She was a studio
perfectionist who would stay in the booth for hours, and the school setting and uniforms of the Baby video were her idea.
</item 156>

<item 157>
Sarah Michelle Gellar hits out at Roblox after her son’s account gets hacked (The Independent - Life and Style, 2023-12-06T16:45:51+00:00)
In a statement to The Independent, a Roblox spokesperson revealed the company is looking into Gellar’s complaint. “We are looking into this case and we reached
out directly to the user to help. We are committed to ensuring that our users have a positive experience on the platform,” they said. “In partnership with
safety groups, we’ve developed tools and resources like our Parent & Caregiver Guide and other helpful resources for parents to have conversations with their
kids and teens about staying safe, spending controls and protecting their account. Our support team works with parents and users directly 24/7 and can be
contacted with questions here,” they added, including a link to its support page.

The Scooby-Doo star isn’t the only celebrity to publicly call out Roblox’s parental controls.
</item 157>

<item 158>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
"It's kind of a tutorial. All the steps you'd have to do to edge your way back into her life, because she's probably pretty mad at you" she told Radio.com.

"If you follow the directions in this song, chances are things will work out… Or you may get a restraining order."

Image source, Universal Music Group Image caption, Deluxe editions of the album came with collectible Polaroids featuring Taylor's favourite lyrics

11) This Love

Taylor was beginning to experiment with different vocal styles on 1989, and the multi-tracked, semi-whispered performance on this track foreshadows the delicate
sounds of the Folklore and Evermore albums.

The effect is almost aquatic, as though Taylor is drowning in the high tide she depicts in the opening verse. And that suits the song perfectly, with its theme
of cutting someone adrift because they're not ready for a full relationship.

In an interview with the Scholastic book club, Taylor said the song originally started out as a poem in her journal.
</item 158>

<item 159>
‘Mass breach of privacy’: TikTok under fire for tracking users online (The Age, 2023-12-25T18:00:00+00:00)
National mental health organisation Beyond Blue removed the TikTok pixel from its website after being alerted to the tracking issue. “Beyond Blue takes privacy
and security extremely seriously, and we apologise for any concern this has caused,” said a spokeswoman for the organisation. How we tested the TikTok pixel We
downloaded a Chrome extension called Omnibug, which is used to test marketing and analytics tools.

With the extension installed, we visited websites such as Sportsbet, Kmart, Beyond Blue and many others.

We went to sign up for an account on those websites, entering personal information including our full name, email address, phone number.

Using Omnibug, we could see in real time that information being sent back to TikTok, often before clicking “I consent” to the website’s privacy policy. TikTok
uses a tool called “automatic advanced matching” that sees when a user enters text into a form field or a search box, and if it looks like an email address or
phone number, it scrapes that data.
</item 159>

<item 160>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
Oct. 15: Kelce, Swift make 'SNL' cameos

The two were spotted out in NYC together and then had a surprise appearance on "Saturday Night Live." Kelce had a cameo in a skit about how much coverage Swift
was getting during games, while the singer introduced the musical act of the night, Ice Spice.

Oct. 22: Swift attends fifth Chiefs game

Swift has now attended games broadcast across all five networks (CBS, NBC, Fox, ESPN and Amazon). This week, she is watching the Chiefs face the Chargers and
will be shown on CBS. She is sporting a Chiefs sweatshirt and is seated next to Kansas City quarterback Patrick Mahomes' wife, Brittany.
</item 160>

<item 161>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In the event MEPs got some bare bones detail.

Asked for a list of these contacts, the commissioner responded that she’d met with Google six times; Microsoft, Meta and TikTok three times each; twice with
Twitter (X); and once apiece with Apple and Amazon. She also said she’d met with the child safety organizations Thorn (twice) and Brave Movement (twice); and
with Tech Alliance and ICANN once apiece.

In wider responses related to concerns about how much commercial interest had influenced the Commission, Johansson highlighted her decision for the
CSAM-scanning proposal to be “technology neutral” — meaning the draft regulation does not support any specific tech solution — with the suggestion being EU
lawmakers had resisted lobbying by companies for a law that would explicitly favor their existing tech tools.

She also denied that only Thorn and Microsoft have technology “that is necessary for the scanning” — claiming that’s “absolutely not true”.

“There are no specific technologies mentioned [in the proposal] and I think this is an important part.
</item 161>

<item 162>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
Like, through thick and thin, sickness and health love," she told MTV.

Drawing directly on conversations she'd had with Lena, the song blends scenes of everyday life (burnt toast, borrowed shirts) with moments of incandescent
tenderness (kisses on sidewalks and late night heart-to-hearts).

In an interview with Elle, Taylor talked wistfully about the couple's ease around each other.

"I've never had that," she said. "[But] now I have more of a grasp on the fact that when you're in a state of infatuation and you think everything that person
does is perfect, it then - if you're lucky - morphs into a real relationship when you see that that person is not in fact perfect, but you still want to see
them every day."
</item 162>

<item 163>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
Head coach Andy Reid was also asked about his star tight end's supposed relationship, to which he quipped, "I set them up."

Sept. 24: Kelce and Swift leave stadium together

"You know when it's time to go." - It's Time To Go

This was the first time the two were photographed together. They walked side by side, Kelce fittingly wearing an outfit with "1989" in the title and Swift
wearing a Chiefs zip-up.

Sept. 24: The two leave in a convertible

"Nothing good starts in the getaway car." - Getaway Car

Swift and Swift were spotted in a convertible, with the tight end driving, after the Chiefs' win. Kelce reportedly rented out a restaurant for a private party
with Swift and his teammates.

"Taylor Swift likes that Travis Kelce 'pursued her' and the two are having a 'great time getting to know each other,'" a source told Entertainment Tonight.
</item 163>

<item 164>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
The singer made a powerful testimony at her conservatorship hearing that June, where she spoke out for the first time about her experience, calling for those
involved to be “put in jail”. Following the testimony, Federline expressed his support for the singer, saying he “only hopes the best for her because when the
best for her is achieved, it’s the best for their kids.”

“The best thing would be for their mom to be healthy and happy,” his lawyer said in a statement at the time. “And if either of those things aren’t true, it
doesn’t provide for the best setting for custody to be exercised.”

Britney Spears poses with her sons Jayden James and Preston at Dodger Stadium in 2013 (Getty Images)

In June 2022, Spears married her longtime boyfriend Sam Asghari during an intimate ceremony at their Los Angeles home, just one month after the singer revealed
she suffered a miscarriage.
</item 164>

<item 165>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

It may be over a decade since Britney Spears and Kevin Federline ended their marriage, but the former couple continue to have their ups and downs when it comes
to co-parenting their two teenage sons, Sean Preston and Jayden.

Ahead of the release of the pop star’s memoir, The Woman in Me, which is due for release on 24 October, fans are anticipating Spears will share new details
about her relationship with her second husband, Federline.
</item 165>

<item 166>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
They welcomed two sons together, Preston and Jayden, before divorcing in 2007. At the time of the divorce, they split custody, but a few months later, Federline
would receive sole physical custody because of what a judge called Spears' "habitual, frequent and continuous use of controlled substances and alcohol."

In 2008, when Spears began experiencing trouble with her mental health, Federline was awarded sole legal custody as well. Spears was given visitation rights. In
her recently released memoir, "The Woman in Me," she claimed that she agreed to her conservatorship for her kids.

"Because I played by the rules, I was reunited with my boys," Spears explained.

She eventually gained more custody, though Federline has remained the kids' primary caregiver. They have lived with him since the divorce. Earlier this year,
they moved to Hawaii with Spears' approval.

After years of getting along, some tension began to show in 2022.
</item 166>

<item 167>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
When she arrives, so does another Swat team. “I’m a five-foot four-inch pop singer who calls everyone sir and ma’am,” she writes. “They treated me like I was a
criminal or predator.”

The conservatorship clamps down on her life, ruled by her father, who she alleges was “an alcoholic, someone who’d declared bankruptcy, who’d failed in
business, who’d terrified me as a little girl”. She is medicated and surveilled. Her dates are required to agree to background checks and blood tests, made to
sign NDAs, and receive a full rundown of her sexual history before the first date. “The insanity of this system kept me from finding basic companionship, having
a fun night out or making new friends – let alone falling in love,” Britney writes. “It was just the worst thing that could possibly ever happen to my music, my
career and my sanity.”
</item 167>

<item 168>
Taylor Swift has already sold over $100 million of tickets for her concert movie. Theaters nationwide brace for impact (Fortune, 2023-10-10T20:11:16+00:00)
We want to create an atmosphere.”

Concert films, of course, aren’t anything new. Just last month, the Talking Heads classic “Stop Making Sense” returned to theaters for a decades-later encore.
But “The Eras Tour” heralds something new and potentially game-changing in the movie industry.

Two of the biggest stars on the planet — Swift and , in December under a very similar arrangement, Beyoncé — are heading into cinemas in first-of-their-kind
deals made directly with AMC Theaters that circumvent Hollywood studios and which, for now, leave streamers waiting on the sidelines.

But how did the once declared-for-dead multiplex become the go-to place this fall a pair of stars previously at home on Netflix?

When studios began diverting some of their titles to streaming platforms, movie theaters began thinking harder about how they could fill their screens — a
question exacerbated this autumn by an actors strike that’s led to the postponement of big releases like “Dune: Part Two.”
</item 168>

<item 169>
When pop culture and sport collide: A timeline of Taylor Swift’s NFL takeover (The Age, 2023-09-26T05:26:05+00:00)
87 with gusto.

The 12-time Grammy winner appeared to shout “let’s f—ing go” after Kelce scored a touchdown before chest-bumping other Chiefs fans. Considering Swift is known
for being an Eagles fan – she’s originally from Pennsylvania and even references the team in Gold Rush – her outward support for the Kelce’s team seemed extra
telling. Swifties were immediately on high alert, with some capturing Swift and Kelce leaving the stadium together. If that wasn’t enough, extra observant fans
were able to note that Kelce’s blue and white post-game outfit was supposedly labelled the “1989 bedroom painting set”, perhaps an intentional reference to
Swift’s 2014 album, which she will be re-releasing in October. Swift’s penchant for Easter eggs must be rubbing off on the tight end player. As if this weren’t
enough subtle references already, they were also spotted in a “getaway car” together outside the stadium – potentially a nod towards her 2017 track.
</item 169>

<item 170>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
In the couple’s initial divorce settlement, which was finalised in July 2007, they were granted joint legal and physical custody over their two children.

Singer Britney Spears with ex-husband Kevin Federline in 2006 (Getty Images)

Spears suffered a mental breakdown in 2008 and was placed on a 5150 psychiatric hold, leaving Federline to retain sole custody of their boys. In February of
that year, Spears entered into a conservatorship with her father Jamie Spears, who took complete control over her assets.

Since Spears and Federline’s divorce, it seemed the two were amicably co-parenting their sons when they were seen supporting their boys at their soccer and
football games. Federline moved on to his now wife Victoria Prince. The two share daughters Jordan Kay, 12, and Peyton Marie, nine.

In 2018, things took a turn when Federline requested an increase of $20,000 a month more child support payments from Spears.
</item 170>

<item 171>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Taylor Swift has revealed when her relationship with Travis Kelce really started.

The 33-year-old singer spoke candidly about the romance during a recent interview with Time after she was named the magazine’s 2023 Person of the Year. Speaking
to the publication, she said she connected with Kelce in July, after he confessed on his podcast that he tried and failed to give her a friendship bracelet with
his phone number on it during one of her Eras Tour shows.
</item 171>

<item 172>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
He later issued an apology to Spears on Instagram, writing: “I’ve seen the messages, tags, comments, and concerns and I want to respond. I am deeply sorry for
the times in my life where my actions contributed to the problem, where I spoke out of turn, or did not speak up for what was right. I understand that I fell
short in these moments and in many others and benefited from a system that condones misogyny and racism.”

In June 2021, he also shared his support for Spears after she testified publicly in a bid to end her conservatorship, which was controlled by her father, Jamie
Spears. In a Los Angeles court hearing at the time, Spears alleged that she had been forced to take lithium against her will. She also claimed that the team
managing her conservatorship had prevented her from having another baby by refusing to remove her IUD.

“After what we saw today, we should all be supporting Britney at this time.
</item 172>

<item 173>
Young Taylor Swift fans go viral for struggling to open the star's CD: 'Making me laugh' (FOX News - Lifestyle, 2023-11-11T10:00:36+00:00)
The girls — Lilly, Henslee and Annika — can be heard struggling to figure out how to get the CD out without breaking it or looking for a button to press in
order to release it from the case.

Schmidt watched the girls' efforts, saying, "You guys are making me laugh because this is how we used to listen to music."

Seconds later, Lilly can be seen pressing the middle of CD, releasing it from the case.

FIRST CD TO BE COMMERCIALLY PRODUCED WAS 41 YEARS AGO TODAY: WILL CDS MAKE A COMEBACK?

The girls were amazed when they finally were able to get their hands on the soundtrack.

"The girls' struggle with the CD was a wake-up call to how times have changed since we ‘cut the cord,’" Schmidt commented.

The mothers of the girls could not help but laugh as they realized just how different things are now, thanks to technology.
</item 173>

<item 174>
Taylor Swift has already sold over $100 million of tickets for her concert movie. Theaters nationwide brace for impact (Fortune, 2023-10-10T20:11:16+00:00)
Greg Marcus has been in the movie business for years but he never expected to be urging moviegoers to take out their phones during a film — let alone to be
crafting friendship bracelets in preparation for an opening weekend.

But there the chief executive and chair of the Marcus Corporation is in a promotion for his theater chain headquartered in Milwaukee, Wisconsin, stringing beads
together while humming “Shake It Off.”

Movie theaters are readying for an onslaught like they’ve never seen before, beginning Friday when “Taylor Swift: The Eras Tour” debuts. The concert film,
compiled from several Swift shows at Southern California’s SoFi Stadium, is expected to launch with $100 million, or possibly more. Advance ticket sales
worldwide have already surpassed $100 million.

Swifties will descend. Dancing will be encouraged.

“This is different,” says Marcus. “Take your phone out. Take selfies. Dance, sing, get up, have a good time. We want to create an atmosphere.”
</item 174>

<item 175>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
"Well I would say that Travis Kelce's had a lot of big catches in his career. This would be the biggest."

Sept. 26: Chiefs games get even more popular

"Welcome to New York (*New Jersey), it's been waiting for you." - Welcome to New York

The defending Super Bowl champions are already one of the more popular teams in the league, but it is becoming the hottest ticket in town, no matter what town
that is.

"Since Swift's appearance at the Chiefs game on Sunday, the Jets have sold more tickets for their game against the Chiefs in a single day than since the season
started -- by more than double," a representatives at StubHub told to Town & Country magazine.

Sept. 27: Mahomes confirms he met Swift

"It was enchanting to meet you, all I can say is I was enchanted to meet you."
</item 175>

<item 176>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
Image source, Republic Records Image caption, Artwork for the re-recorded version of 1989 has a beach vibe, in contrast to the Polaroid aesthetics of the
original

16) New Romantics

Proof that even Taylor gets it wrong: New Romantics, one of her most beloved songs, was originally held back as a bonus track.

It's a beast, though. An armour-plated anthem to resilience and power, where Taylor takes all the pain that's come her way and uses it to make herself
bulletproof.

"Heartbreak is the national anthem, we sing it proudly," she declares, while glitterballs shatter around her. "I could build a castle out of all the bricks they
threw at me."

That defiance also acts as a bridge to her next album, Reputation, which dismantled her critics, one-by-one.
</item 176>

<item 177>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
While celebrities like Madonna, Paris Hilton, and Selena Gomez attended the festivities, Spears’ close family – her mother Lynne, father Jamie, sister
Jamie-Lynn, and her two sons – were not present at the nuptials.

Although their marriage last only 14 months, with Asghari filing for divorce in August this year, the actor and former dancer was previously praised by fans
over his continuing support for Spears amid her conservatorship and custody battle.

In August 2022, Federline claimed during an interview with ITV that their teenage sons found it “tough” seeing their mother sharing nude photos online, saying:
“I can’t imagine how it feels to be a teenager having to go to high school.”

Spears hit back at her ex-husband in a statement shared to her Instagram Stories responding to Federline’s “hurtful” comments.
</item 177>

<item 178>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
"Whereas now I go in thinking, 'How long do we have on the clock before something comes along and puts a wrench in it, or your publicist calls and says this
isn't a good idea?"

Interestingly, an early draft of the lyrics had the couple fleeing the city and blotting out the pressures of the world, an idea which eventually resurfaced in
I Know Places.

10) How You Get The Girl

What's that? An acoustic guitar? Surely not...

This is one of the few 1989 tracks you can imagine working as a country song, if it was stripped of its whip-crack snare drums and buzzing basslines.

Over that backing, Taylor turns agony aunt, dispensing advice on how to win back someone's heart... although her solutions (standing outside their house in the
rain, bombarding them with cute photos) suggest she hasn't quite weaned herself off Love, Actually just yet.

"It's kind of a tutorial.
</item 178>

<item 179>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
Only this time, she got to say everything she wanted.

Image source, Universal Music Group Image caption, The video for Shake It Off was filmed under intense secrecy

6) Shake It Off

Rattling like a bag of spanners, Shake It Off is a 21st Century Hey Mickey, a honking great party record with a chorus that drills so far into your brain you
start seeing lights.

It was the last song recorded for 1989, and Taylor arrived at the studio with a challenge for her co-writers Max Martin and Johan "Shellback" Schuster: "We need
drums that make even the person who's having a terrible night at the wedding [go], 'Oh, it's my song!'"

Like Blank Space, Shake It Off is a response to celebrity takedown culture. Taylor lists all of her supposed flaws ("She's an airhead!' 'She dates too many
men!") with a defiant "so what?
</item 179>

<item 180>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
There is no love lost for her family

Britney writes about how she was always made to feel she was not enough as a kid; her father’s alleged alcoholism, neglect and brutal standards; how her mother
always made her feel less-than. She is unsparing about her younger sister, who she characterises as a brat who was spared the pain of Britney’s impoverished
childhood because of her success. “My mom and I had to witness the ugliness and the violence without believing that there was anywhere else to go.”

Even once Britney is the biggest pop star in the world, her parents still seem to have an undue say in the running of her career, including making her sit for
humiliating TV interviews – why exactly that is remains unanswered. Her father seizes control legally with the imposition of the conservatorship, telling her,
chillingly, “I am Britney Spears now,” and her family appear to live off her dime while she lives an extraordinarily restricted life.
</item 180>

<item 181>
Concert movies are the future of pop music fandom (Polygon, 2023-11-07T17:01:00+00:00)
For fans, The Eras Tour offered up-close, intimate access to a show they never would have been able to attend otherwise.

In July, Pitchfork reported that the average cost of a ticket for the North American leg of Swift’s Eras Tour was $3,801 — a 2,321% increase from her 2018
Reputation Stadium Tour, where the average resale price for North American shows was $157. Taylor Swift: The Eras Tour tickets are $19.89 for adults. And people
buying those tickets don’t even have to wait in the Ticketmaster queue of terror.

In February, one of the other biggest musical artists in the world, K-pop septet BTS, released a filmed version of their “Yet to Come” concert, which had been a
one-night-only performance for 50,000 lucky fans in Busan, South Korea. The concert film made more than $50 million worldwide, even though the show had
previously been streamed via Korean platform Weverse, allowing a reported 49 million fans to watch at home.
</item 181>

<item 182>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
In this way, Meta goes through great lengths to avoid meaningfully complying with COPPA, looking for loopholes to excuse its knowledge of users under the age of
13 and maintain their presence on the Platform.

The other complaints in the lengthy lawsuit have softer edges, such as the argument that use of the platforms contributes to poor body image and that Meta has
failed to take appropriate measures. That’s arguably not as actionable. But the COPPA stuff is far more cut and dry.

“We have evidence that parents are sending notes to them about their kids being on their platform, and they’re not getting any action. I mean, what more should
you need? It shouldn’t even have to get to that point,” Bonta said.

“These social media platforms can do anything they want,” he continued. “They can be operated by a different algorithm, they can have plastic surgery filters or
not have them, they can give you alerts in the middle of the night or during school, or not.
</item 182>

<item 183>
‘I was being ritually tortured’: the most shocking moments in Britney Spears’ memoir (The Guardian, 2023-10-24T18:37:25+00:00)
She has never really known freedom

As a child, Britney escaped her difficult home life – her alcoholic father often rowing with her mother – into the outdoors, which “gave me a sense of aliveness
and danger”, she writes. Performing also makes her feel invincible. But by the age of 16, she is public property – incapable of going outside without being
mobbed, and her love of singing and dancing now a lucrative resource.

By the time of her second album, she wants for so little: skinny-dipping with her dancers after playing Rock in Rio in January 2001 is one of her happiest
memories. “It was a taste of rebellion and freedom, but I was just having fun and being a 19-year-old,” she writes.
</item 183>

<item 184>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
The song is all about the necessity of pain, she told Popcrush.

"For most people that I've known who've fought through struggle, a lot them who have really just faced the pain head on have come out OK a lot faster than the
ones who just pretended to be in denial of it."

Image source, Getty Images Image caption, The star gave an Alice In Wonderland-themed performance at the 2013 Grammy Awards

14) Wonderland

"It's all fun and games til someone loses their mind."

After dressing as the Mad Hatter at the 2013 Grammy Awards, Taylor returned to Lewis Carroll's Alice In Wonderland for this EDM-tinged banger.

The song describes a fling with a "green-eyed" man (Styles again?) with whom she "fell down a rabbit hole" where "nothing's as it seems" until, in the end, "we
both went mad".
</item 184>

<item 185>
‘Mass breach of privacy’: TikTok under fire for tracking users online (The Age, 2023-12-25T18:00:00+00:00)
Strategic Policy Institute researcher Samantha Hoffman said the data collected by TikTok’s pixel was similar to that of US-based tech giants Google and Meta,
but the difference was “the intent”.

Advertising data had “incredible propaganda value”, she said. Loading “If you think about that, plus the access that TikTok is required to give the Chinese
government, that’s the problem.” In November 2022, TikTok changed its privacy policy to make it explicitly clear user data can be accessed by some employees
from across the world, including China. “They talk about how even data collected overseas can be used by the company and its partners, and would be kept private
unless security organisations make demands of it,” Hoffman said.
</item 185>

<item 186>
‘Latin artists have been paving the way for deals that offer more control, transparency, and better economics.’ (Music Business Worldwide,
2023-12-07T20:32:11+00:00)
We are in a world where music discovery and consumption are now primarily digital, and artists have now understood that. They look for partners who get it too
and whose expertise will allow them to leverage digital platforms to reach new and existing audiences wherever they are.

“Artists today are also much more conscious of their career trajectory and look for better deals, with more freedom, more transparency, and more options.”

This is especially the case in Spanish-speaking markets, where music fans are amongst the most engaged audiences in the world, whether on digital platforms or
on social media. Music content is consumed with more frequency, in different formats, across multiple platforms and through different aspects related to the
track.

Beyond that, artists today are also much more conscious of their career trajectory and look for better deals, with more freedom, more transparency, and more
options. They want to keep ownership of their masters, and get better economics.
</item 186>

<item 187>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
They choose to do things that maximize the frequency of use of that platform by children, and the duration of that use. They could end all this today if they
wanted, they could easily keep those under 13 from accessing their platform. But they’re not.”

You can read the mostly unredacted complaint here.

(This story has been updated with a comment from Meta.)
</item 187>

<item 188>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
Spears went on to file for divorce from Federline in November 2006, citing “irreconcilable differences” as the reason for their split. In the couple’s initial
divorce settlement, they were granted joint legal and physical custody over their two children. While it appeared they were on good terms after their
separation, things took a turn in 2018 when Federline requested an increase of $20,000 a month more child support payments from Spears.

After months of court discussions, Federline rejected Spears’s child support proposal and instead doubled his request to $40k a month. A settlement was finally
reached between the two parties in September 2018, with Spears increasing her child support payments to Federline from $20,000 to $35,000 a month.

Federline has since moved on from the relationship, as he married volleyball player Victoria Prince in 2013. They now share two daughters, Jordan, 10, and
Peyton, eight.
</item 188>

<item 189>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
This isn't fun for me'. But my second reaction was, 'Hey, that's actually a really interesting character they're writing about: She jet-sets around the world
collecting men - and she can get any of them, but she's so clingy that they leave and she cries in her marble bathtub surrounded by pearls'.

"I was like, 'I can use this'."

Lyrically, it contains some of her best lines ("darling, I'm a nightmare dressed like a daydream") and there's a delicious attention to detail - with a pen
click signifying every new entry in her little black book.

Shout-out to all the lonely Starbucks lovers; and to Chicago indie band Hard Femme who took that misheard lyric and made it a real song. Those search engine
clicks gotta be lucrative, right?
</item 189>

<item 190>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
"I would never have said anything like that on a previous album," she told Ryan Seacrest.

"My previous albums have always been, 'I was right, you were wrong'. What happens when you grow up is you realise that the rules in a relationship are very
blurred. It gets very complicated, very quickly."

4) Out Of The Woods

One of 1989's strengths is how the music reflects the emotional tenor of the words. Here, that means frantic anxiety.

As Taylor and her partner run from forces that seek to destroy them, they're pursued by pounding drums and rushing synths. And there's a desperation to her
voice, as though she's repeating "everything's fine, everything's fine, everything's fine," against evidence to the contrary.

By the middle 8, it seems they've made a clean getaway. Then car brakes are slammed, and it's "twenty stitches in a hospital room".

In interviews, Taylor delighted in revealing this was based on a true story.
</item 190>

<item 191>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
They now share two daughters, Jordan, 10, and Peyton, eight.

Adnan Ghalib: 2007 to 2008

Spears met British paparazzo Adnan Ghalib in 2007, shortly after she decided to shave her hair off in front of approximately 70 photographers. They only dated
for about a year, as the relationship ended in 2008.

In the 2021 Netflix documentary, Britney vs Spears, Ghalib spoke candidly about the romance, claiming: “It was a very simple, very easy relationship, you know?
But between her fans and everybody else, it was like I was the bad guy.”

The former couple split in 2008 after Ghalib reportedly pulled a pregnancy test-buying stunt for publicity. In 2009, Jamie Spears filed a restraining order
against Ghalib, which ordered the photographer to stay away from the singer and her family until 2012.
</item 191>

<item 192>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
But at the same time, they're overdoing it a little bit."

Jason also chimed in on the matter, saying, "I just think the NFL is not used to celebrities coming to the games. Like basketball has it all figured out.
They're all courtside, they're sitting there. They show 'em once or twice, but then they get back to the game."

Oct. 12: Swift attends Chiefs-Broncos

"Now it's too late for you and your white horse *Bronco, to come around" - White Horse

One day after her movie premiere, Swift is in the house for the Chiefs' "Thursday Night Football" divisional matchup against the Broncos. The game is taking
place at Arrowhead Stadium, where Swift has performed herself and attended a game before. According to Al Michaels, the game will have minimal Swift coverage,
though so far there has already been a mention of the superstar.

Oct.
</item 192>

<item 193>
The UK just laid out new rules for the internet — it only gets harder from here (The Verge, 2023-11-09T00:01:00+00:00)
Ofcom recommends these platforms implement policies like not allowing strangers to send direct messages to children, using hash matching to detect and remove
CSAM, maintaining content and search moderation teams, and offering ways for users to report harmful content.

Large tech platforms already follow many of these practices, but Ofcom hopes to see them implemented more consistently. “We think they represent best practice
of what’s out there, but it’s not necessarily applied across the board,” Whitehead says. “Some firms are applying it sporadically but not necessarily
systematically, and so we think there is a great benefit for a more wholesale, widespread adoption.”

There’s also one big outlier: the platform known as X (formerly Twitter). The UK’s efforts with the legislation long predate Elon Musk’s acquisition of Twitter,
but it was passed as he fired large swaths of its trust and safety teams and presided over a loosening of moderation standards, which could put X at odds with
regulators.
</item 193>

<item 194>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 194>

<item 195>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In a blog post ahead of today’s hearing — which deploys a crisis-PR-esque headline claim of “setting the record straight” — she criticized the article as “a
series of insinuations looking for a home”; claiming it paired an outline of “a selection of meetings I had, of events I attended, or conferences I addressed”
with “a conspiratorial tone” in an attempt “to create the impression of financial influence where there is none”.

Fotiadis was asked by the LIBE committee about the accusation that the journalists had, essentially, been spreading disinformation — and specifically whether he
believed Johansson and the Commission’s response to it amounted to a restriction on media freedom. He responded by saying he did not think that was the case.
But went on to express surprise at how the Commission had reacted to the scrutiny — to its instinct to deploy “spin-doctor” tactics to try to discredit the
article, rather than engaging with the substance of the concerns being raised.
</item 195>

<item 196>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
$28 billion. And just like that, their target will be met.

USA Today via Reuters NFL, American Football – Taylor Swift reacts while sitting next to Donna Kelce watching the Kansas City Chiefs vs Chicago Bears game
during the first half at GEHA Field at Arrowhead Stadium, Kansas City, Missouri, USA | Image Credits: Denny Medley-USA TODAY Sports/Reuters

And while analysts like Stephen A. Smith may go around telling people they should be embarrassed of themselves for getting so invested in someone else’s
relationship, it is good business for the NFL. TMZ reported that #87’s jersey sales skyrocketed 400% and his Instagram followers by 276%. Yahoo Finance reported
a 53% rise in viewership among teen girls. Who would have thought in their wildest dreams that the NFL would manage to rope in this part of the population? The
October 1 matchup between the Chiefs and the Jets drew 27 million viewers.
</item 196>

<item 197>
When pop culture and sport collide: A timeline of Taylor Swift’s NFL takeover (The Age, 2023-09-26T05:26:05+00:00)
Suddenly, football fans and Swifties were living through this surprising collision. Swift lyrics were infiltrating NFL game commentary, and her fans were
furiously becoming football experts. All that needed to happen was for Swift herself to infiltrate a game, determining once and for all whether there was
anything to these rumours or not. This Is Me Trying

On September 21, Kelce announced on The Pat McAfee Show he had invited Swift to watch one of his games. “I told her, ‘I’ve seen you rock the stage in Arrowhead,
you might have to come see me rock a stage at Arrowhead and we can see which one’s a little more lit,’” he said. “We’ll see what happens in the near future.”
Were they finally about to hard-launch their friendship/potential romance to the world, laying all speculation to rest? Love Story This finally brings us to the
fated sighting of Swift at Arrowhead Stadium on Monday, cheering on No. 87 with gusto.
</item 197>

<item 198>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
Spears is also the mother of two children – Sean, 18, and Jayden, 17 – who she shares with her second ex-husband, Kevin Federline.

According to a press release for The Woman in Me, Spears’ memoir is “a brave and astonishingly moving story about freedom, fame, motherhood, survival, faith,
and hope”. Spears’ book is also expected to cover the high-profile legal battle to end her conservatorship, which was dissolved in November 2021 after 13 years.

Throughout her time in the spotlight, specifically during the ‘90s and 2000s, Spears has been in some heavily publicised romances. Unsurprisingly, fans are
anticipating that Spears will detail some of her relationships in The Woman in Me, which is set for release on 24 October.

From Justin Timberlake to her now ex-husband Sam Asghari, here’s everything we know about Britney Spears’ relationships and rumoured romances.
</item 198>

<item 199>
Taylor Swift's 1989: The stories behind her biggest album (BBC News - Entertainment & Arts, 2023-10-13T23:00:08+00:00)
Those search engine clicks gotta be lucrative, right?

Image source, Getty Images Image caption, Many of 1989's songs were supposedly inspired by Taylor's relationship with Harry Styles

3) Style

An epic aural painting of windswept coastlines and propulsive wanderlust, Style is (supposedly) named for Harry Styles, with whom Taylor had a brief
relationship in 2012.

Except she says it was inspired by fashion, and how certain items like a black dress or red lipstick will "never go out of style". That prompted her to write
about the people who'll always be part of your life, even after the flame of romantic love wanes (all of which sounds like a classic piece of deflection to a
probing journalist).

Whichever interpretation you prefer, the song marks a shift in Swift's psychology, as she briefly admits to having been unfaithful.

"I would never have said anything like that on a previous album," she told Ryan Seacrest.
</item 199>

<item 200>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
“This all started when Travis very adorably put me on blast on his podcast, which I thought was metal as hell,” she explained. “We started hanging out right
after that. So we actually had a significant amount of time that no one knew, which I’m grateful for, because we got to get to know each other.”

Swift also confirmed that when she famously first attended Kelce’s game at Arrowhead Stadium in September, she was already dating the NFL star.

“By the time I went to that first game, we were a couple. I think some people think that they saw our first date at that game? We would never be psychotic
enough to hard launch a first date,” she said.

The “Blank Space” singer also acknowledged that although her love life continues to make headlines with every Kansas City Chiefs game she attends, she’s focused
on being there for her partner. She specified that she isn’t trying to hide her relationship from the public eye.
</item 200>
=== END ITEM id=04d572abb2892fbf ===
