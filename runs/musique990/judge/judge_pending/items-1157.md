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

=== ITEM id=b31bb21d41622be7 ===
Gold sentences and facts:
Sentence 0: The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013 -- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
  Fact 0.0: The original U.S. version of the show aired on ABC from August 16, 1999 to June 27, 2002.
  Fact 0.1: The original U.S. version of the show was hosted by Regis Philbin.
  Fact 0.2: The daily syndicated version of the show began airing on September 16, 2002.
  Fact 0.3: The daily syndicated version of the show was hosted for eleven seasons by Meredith Vieira until May 31, 2013.
  Fact 0.4: Later hosts included Cedric the Entertainer in the 2013–14 season.
  Fact 0.5: Terry Crews was the host in the following season, 2014–15.
  Fact 0.6: Chris Harrison began hosting the show on September 14, 2015.
Sentence 1: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and was later syndicated to cable television for rebroadcast.
  Fact 1.0: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film.
  Fact 1.1: The Wild Women of Chastity Gulch was directed by Philip Leacock.
  Fact 1.2: The Wild Women of Chastity Gulch starred Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany, and Lisa Whelchel.
  Fact 1.3: The Wild Women of Chastity Gulch was executive produced by Aaron Spelling.
  Fact 1.4: The Wild Women of Chastity Gulch premiered on ABC on October 31, 1982.
  Fact 1.5: The Wild Women of Chastity Gulch was later syndicated to cable television for rebroadcast.
Sentence 2: Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels (1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed (1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
  Fact 2.0: Aaron Spelling was born on April 22, 1923.
  Fact 2.1: Aaron Spelling died on June 23, 2006.
  Fact 2.2: Aaron Spelling was an American film and television producer.
  Fact 2.3: Aaron Spelling's works include the TV program Charlie's Angels (1976–81).
  Fact 2.4: Aaron Spelling's works include the TV program The Love Boat (1977–86).
  Fact 2.5: Aaron Spelling's works include the TV program Hart to Hart (1979–84).
  Fact 2.6: Aaron Spelling's works include the TV program Dynasty (1981–89).
  Fact 2.7: Aaron Spelling's works include the TV program Beverly Hills, 90210 (1990–2000).
  Fact 2.8: Aaron Spelling's works include the TV program 7th Heaven (1996–2007).
  Fact 2.9: Aaron Spelling's works include the TV program Charmed (1998–2006).
  Fact 2.10: Aaron Spelling served as producer of Mod Squad (1968–1973).
  Fact 2.11: Aaron Spelling served as producer of The Rookies (1972–1976).
  Fact 2.12: Aaron Spelling served as producer of Sunset Beach (1997–1999).

Retrieved items:
<item 1>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 1>

<item 2>
Crook & Chase
Crook & Chase is an American television talk show hosted by Lorianne Crook and Charlie Chase, focusing primarily but not exclusively on country music.
</item 2>

<item 3>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle (2004 -- 2012), Lila West in the Showtime
series Dexter (2007), Gaia in the Starz miniseries Spartacus: Gods of the Arena (2011), Olivia Charles in The CW series Ringer (2011 -- 2012), Helena G. Wells
in the Syfy series Warehouse 13 (2010 -- 2014), Stahma Tarr in the Syfy series Defiance (2013 -- 2015), Fiona / the Black Fairy in the ABC series Once Upon a
Time (2016 -- 2017) and Antoinette in the CW series The Originals (2018).
</item 3>

<item 4>
Wild Case Files
Wild Case Files is a documentary television series that premiered in the United Kingdom in July 2006 on the National Geographic Channel.
</item 4>

<item 5>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 5>

<item 6>
Mishael Morgan
Marie - Charms Mishael Morgan (born July 15, 1986) known professionally as Mishael Morgan, is a Trinidadian - Canadian actress known for the role of Hilary
Curtis on CBS Daytime soap opera, The Young and the Restless.
</item 6>

<item 7>
Anne Aston
Anne Aston (born Anne Lloyd, 1 January 1948 in Glasgow, Scotland) is an actress and television presenter best known as the hostess of "The Golden Shot" in the
late 1960s and early 1970s.
</item 7>

<item 8>
Amy McKenzie
Amy McKenzie (born August 2, 1959 in Appleton, Wisconsin) is an American producer, director, and actress. She is one of the founders of the New Age Vaudeville
theatre company and the Third Avenue Playhouse.
</item 8>

<item 9>
The Naked Wine Show
Sterling has blogged for and hosted "The Naked Wine Show" since 2008 and has written for the show in Canada's "National Post" newspaper about her travels to
wine destinations like France's Blois and Chaumont.
</item 9>

<item 10>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 10>

<item 11>
The Gospel Bill Show
The Gospel Bill Show is a Christian-values based television show that was produced by Willie George Ministries from June 4, 1981 to May 12, 1993. (Later
episodes were titled as Adventures in Dry Gulch but featured the same characters and premise.)
</item 11>

<item 12>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 12>

<item 13>
Can't Pay? We'll Take It Away!
The first series introduces five initial cast members: Paul Bohill, Steve Pinner, Mike Allonby, Terry Jones, and Steve Wood. The day after the broadcast of the
first programme, Allonby died aged 47 at his home in Wales. Both Jones and Wood subsequently only appeared in the first series, with Bohill and Pinner (High
Court Solutions) the only two cast members who went on to appear in series two. The first three episodes became the most watched programme on the channel that
week, with episodes four and five placing at second and third, respectively.
</item 13>

<item 14>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 14>

<item 15>
Camilla Luddington
Luddington has worked mainly in the United States. In February 2011, the Daily Mail described her as ``on the path to fame and fortune after being cast as
Catherine Middleton in William & Kate: The Movie, a TV movie about the relationship between Prince William and Catherine`` Kate ''Middleton. Luddington joined
the cast of the Showtime comedy - drama series Californication for its fifth season, playing a nanny. She also joined the cast of season five of the HBO vampire
drama True Blood, as Claudette Crane, a faerie. In July 2012, Luddington joined the cast of Grey's Anatomy as Dr. Jo Wilson in a recurring role. In June 2013 it
was announced that she would be a series regular from season ten onward. In October 2012, Camilla appeared on a Halloween special of E!'s popular fashion
programme, Fashion Police, alongside a panel of Joan Rivers, Kelly Osbourne, George Kotsiopoulos and Kris Jenner.
</item 15>

<item 16>
Melbourne
Television shows are produced in Melbourne, most notably Neighbours, Kath & Kim, Winners and Losers, Offspring, Underbelly , House Husbands, Wentworth and Miss
Fisher's Murder Mysteries, along with national news-based programs such as The Project, Insiders and ABC News Breakfast. Melbourne is also known as the game
show capital of Australia; productions such as Million Dollar Minute, Millionaire Hot Seat and Family Feud are all based in Melbourne. Reality television
productions such as Dancing with the Stars, MasterChef, The Block and The Real Housewives of Melbourne are all filmed in and around Melbourne.
</item 16>

<item 17>
Who Wants to Be a Superhero?
Who Wants to Be a Superhero? was a super hero genre reality TV series broadcast on the Sci Fi Channel produced by Nash Entertainment and POW! Entertainment. The
show was created by Stan Lee and Nash Entertainment. a junior version of the show was broadcast on BBC Two/CBBC in the UK.
</item 17>

<item 18>
Walker, Texas Ranger
Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra
Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker
Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco
Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
</item 18>

<item 19>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 19>

<item 20>
Hell's Kitchen (American season 2)
Season 2 of Hell's Kitchen was cast during November 2005, started on June 12, 2006 and concluded on August 14, 2006. The winner was Heather West. Her prize was
the position of executive chef at the Red Rock Resort Spa and Casino in Las Vegas with a salary of $250,000, where she worked as chef at the Terra Rossa
Restaurant.
</item 20>

<item 21>
The Challenge (TV series)
The Challenge (originally known as Road Rules: All Stars, followed by Real World / Road Rules Challenge) is a reality game show on MTV that is spun off from the
network's two reality shows, Real World and Road Rules. It features alumni from these two shows, in addition to first - time cast members called 'Fresh Meat',
alumni from Are You the One?, and relatives of these cast members called 'Bloodlines', competing against one another for a cash prize. The Challenge is
currently hosted by T.J. Lavin. The series premiered on June 1, 1998. The title of the show was originally Road Rules: All Stars before it was renamed Real
World / Road Rules Challenge by the show's 2nd season, then later abridged to simply The Challenge by the show's 19th season. The series initially used no hosts
but instead a former cast member who had been kicked off his or her season, providing assignments as ``Mr. ''or`` Ms. Big'' (David ``Puck ''Rainey, David
Edwards, and Gladys Sanabria served this role).
</item 21>

<item 22>
I Love Money
I Love Money is an American reality television series airing on VH1 and produced by 51 Minds Entertainment, a subsidiary of Endemol, and is a spin-off of
"Flavor of Love", "Charm School", "I Love New York", "Rock of Love", "Real Chance of Love", "For the Love of Ray J", "Daisy of Love" and "Megan Wants a
Millionaire". Former contestants on these shows compete in physical and mental challenges, aiming for a $250,000 grand prize. Created by executive producers
Cris Abrego and Mark Cronin.
</item 22>

<item 23>
Brittany Petros
Brittany Petros (born September 9, 1974) is an American actress, producer, and television personality. She first rose to fame as a cast member on the first
season of the reality-television competition "Big Brother" (2000), and has since gone on to appear as an actress in various roles. She has also done extensive
work in production and casting roles.
</item 23>

<item 24>
When Love Comes to Town (TV series)
When Love Comes to Town is an Australian dating reality television series that first aired on the Nine Network on 20 May 2014. The series is hosted by Natalie
Gruzlewski, who previously also hosted a similar series The Farmer Wants a Wife.
</item 24>

<item 25>
Who Wants to Be a Millionaire?
Who Wants to Be a Millionaire? (informally Millionaire) is an international television game show franchise of British origin, created by David Briggs, Mike
Whitehill and Steven Knight. In its format, currently owned and licensed by Sony Pictures Television, large cash prizes are offered for correctly answering a
series of multiple - choice questions of increasing (or, in some cases, random) difficulty. The maximum cash prize (in the original British version) was one
million pounds. Most international versions offer a top prize of one million units of the local currency.
</item 25>

<item 26>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 26>

<item 27>
Chris Harrison
Christopher Bryan Harrison (born July 26, 1971) is an American television and game show host, best known for his role as host of the ABC reality television
dating show, The Bachelor since 2002, and its spin - offs The Bachelorette since 2003, Bachelor Pad from 2010 to 2012, Bachelor in Paradise since 2014, the
first season of Bachelor in Paradise: After Paradise in 2015, Bachelor Live in 2016, and The Bachelor Winter Games in 2018. He has also served as the host of
the syndicated version of Who Wants to Be a Millionaire? since 2015.
</item 27>

<item 28>
Cash Cab (American game show)
Cash Cab Title card for both Canadian and U.S. versions Genre Game show Created by Adam Wood Presented by Ben Bailey (New York version) Beth Melewski (Chicago
version) Country of origin United States Original language (s) English No. of seasons 6 Production Producer (s) Lion Television Running time 24 -- 26 minutes
Release Original network Discovery Channel Original release December 5, 2005 (2005 - 12 - 05) -- April 18, 2012 (2012 - 04 - 18) Chronology Related shows Cash
Cab External links Official website dsc.discovery.com/fansites/cashcab/cashcab.html
</item 28>

<item 29>
Richard Hatch (Survivor contestant)
Richard Holman Hatch Jr (born April 8, 1961) is an American former reality television contestant. In 2000, he won the first season of the CBS reality series
Survivor. He was a contestant on a subsequent All - Stars season of Survivor, on one season of Celebrity Apprentice, and on one season of The Biggest Loser.
</item 29>

<item 30>
Thrill of a Lifetime
Thrill of a Lifetime is a television reality series (before that term was coined) created by Sidney M. Cohen (who also directed many of the episodes) and Willie
Stein. It was telecast from 1981 to 1988 in Canada on the CTV network. "Thrill of a Lifetime" gave viewers the chance to live their dreams, with thrills ranging
from daredevil adventures to the romantic. The program was hosted by Doug Paulson, with Teri Austin joining as co-host later in its run. One of the program's
more notable episodes was in its first season, when it arranged for an aspiring model named Shannon Tweed to pose for Playboy, which led to her becoming 1982's
Playmate of the Year and launching an acting career.
</item 30>

<item 31>
Jess Walton
Jess Walton (born February 18, 1949) is an American actress, best known for her role as Jill Abbott on the CBS soap opera, The Young and the Restless.
</item 31>

<item 32>
Just Men!
Just Men! is an American game show that aired on NBC Daytime from January 3 to April 1, 1983. The show starred Betty White, who won an Emmy award for her work
on the show, with Steve Day announcing.
</item 32>

<item 33>
The Million Dollar Drop
The Million Dollar Drop is a game show which airs on Nine Network in Australia and is based on the UK series "The Million Pound Drop Live". However, unlike the
original UK version, it is not broadcast live, and there are several changes to the format. The show premiered on 21 March 2011 and is hosted by Eddie McGuire.
</item 33>

<item 34>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle and Lila West in the Showtime series Dexter.
She is also known for her recurring roles as Gaia in the Starz miniseries Spartacus: Gods of the Arena, as Olivia Charles in The CW series Ringer, as Helena G.
Wells in the Syfy series Warehouse 13, as Stahma Tarr in the Syfy series Defiance, and as the Black Fairy in Once Upon a Time.
</item 34>

<item 35>
Jamie Gold
Jamie M. Gold (born August 25, 1969) is an American television producer, a talent agent, and poker player, based in Malibu, California. He is known for winning
the 2006 World Series of Poker (WSOP) Main Event and currently divides his time between his activities as president of production for the entertainment company,
Buzznation and poker competition, primarily major tournaments. His 2006 WSOP victory is the fourth largest single payout in poker tournament history.
</item 35>

<item 36>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 36>

<item 37>
Heather Morgan
Heather Morgan is an American actress and comedian. She was a cast member and writer on "The Dana Carvey Show", writing and performing such notable skits as
Jenny and First Ladies as Dogs, the latter being called "one of the two or three funniest things on the show" by writer and producer Robert Smigel. Morgan
wrote, produced and starred in the movie "Bark!" which was nominated for a Grand Jury Prize at the 2002 Sundance Film Festival. She is an alum of The
Groundlings.
</item 37>

<item 38>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 38>

<item 39>
Sheree J. Wilson
Sheree Julienne Wilson (born December 12, 1958) is an American actress, producer, businesswoman, and model. She is best known for her roles as April Stevens
Ewing on the American primetime television series Dallas (1986 -- 1991) and as Alex Cahill - Walker on the television series Walker, Texas Ranger (1993 --
2001).
</item 39>

<item 40>
Linda Evans
Linda Evans (born Linda Evenstad on November 18, 1942), is an American actress known primarily for her roles on television. In the 1960s, she gained notice for
playing Audra Barkley, the daughter of Victoria Barkley (played by Barbara Stanwyck) in the Western television series, The Big Valley (1965 -- 1969). However,
she is most prominently known for the role of Krystle Carrington, the devoted wife of Blake Carrington (played by John Forsythe) in the 1980s ABC prime time
soap opera Dynasty, a role she played from 1981 to 1989.
</item 40>

<item 41>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 41>

<item 42>
Whose Line Is It Anyway? (American TV series)
Whose Line Is It Anyway? Genre Comedy Created by Dan Patterson Mark Leveson Presented by Drew Carey Aisha Tyler Starring Ryan Stiles Colin Mochrie Wayne Brady
Country of origin United States Original language (s) English No. of seasons 14 No. of episodes 314 (list of episodes) Production Running time 22 minutes
Production company (s) Hat Trick Productions Warner Bros. Television Angst Productions Warner Horizon Television Release Original network ABC (1998 -- 2004) ABC
Family (2005 -- 2007) The CW (2013 --) Picture format 4: 3 (ABC) HDTV 1080i (The CW) Original release August 5, 1998 (1998 - 08 - 05) -- present Chronology
Related shows Whose Line Is It Anyway? (UK TV series) External links Website
</item 42>

<item 43>
Tammy Leitner
Tamara Leitner (born July 3, 1972 in San Diego, California) is an investigative TV reporter and former reality television contestant.
</item 43>

<item 44>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 44>

<item 45>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 45>

<item 46>
Josh Flagg
He is an original cast member on the show "Million Dollar Listing Los Angeles" on the Bravo television network. The show follows young real estate agents in Los
Angeles as they sell high-end homes. Flagg has been recognized by "The Wall Street Journal" as one of the top-ranked agents in California and nationally by
sales volume and as a top 25 real estate agent by "The Hollywood Reporter".
</item 46>

<item 47>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 47>

<item 48>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 48>

<item 49>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 49>

<item 50>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 50>
=== END ITEM id=b31bb21d41622be7 ===
