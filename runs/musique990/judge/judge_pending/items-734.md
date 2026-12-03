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

=== ITEM id=42dacdb0045efe23 ===
Gold sentences and facts:
Sentence 0: "Addicted" is Ace Young's second single, after his 2006 song "Scattered". "Addicted" is the first and only single from his self-titled 2008 CD. The song was written by Desmond Child and Andreas Carlsson, who was part of the team who wrote for the Backstreet Boys. It was produced by Desmond Child.
  Fact 0.0: 'Addicted' is Ace Young's second single.
  Fact 0.1: 'Addicted' came after Ace Young's 2006 song 'Scattered'.
  Fact 0.2: 'Addicted' is the first and only single from Ace Young's self-titled 2008 CD.
  Fact 0.3: 'Addicted' was written by Desmond Child and Andreas Carlsson.
  Fact 0.4: Andreas Carlsson was part of the team who wrote for the Backstreet Boys.
  Fact 0.5: 'Addicted' was produced by Desmond Child.
Sentence 1: Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up Diana DeGarmo on stage – which she accepted.
  Fact 1.0: Phillips became the winner.
  Fact 1.1: Phillips beat Sanchez.
  Fact 1.2: Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up Diana DeGarmo on stage.
  Fact 1.3: Diana DeGarmo accepted Ace Young's proposal.

Retrieved items:
<item 1>
The Sopranos (season 6)
The sixth and final season of the HBO drama series The Sopranos was broadcast in two parts, the first beginning on March 12, 2006 and ending after twelve
episodes on June 4, 2006. The first of the final nine episodes premiered on April 8, 2007 with the series finale airing on June 10, 2007. The season was
initially meant to consist of twenty episodes, but creator David Chase asked for one more to properly round out the story. The first part was released on DVD in
region 1 on November 7, 2006, and on Blu - ray on December 19, 2006. The second part was released on DVD and Blu - ray on October 23, 2007.
</item 1>

<item 2>
Love Addict (Mika Nakashima song)
"Love Addict" is the 7th single by Mika Nakashima. It peaked on the Oricon weekly charts at #5 and sold roughly 68,943 copies.
</item 2>

<item 3>
Sabrina the Teenage Witch (disambiguation)
When the series finished its fourth season, several secondary characters left the show, including Martin Mull and Nate Richert. Richert, who played Sabrina's
boyfriend Harvey since the first season, was cut in order to give the show a more ``grown - up look ''as Sabrina was about to attend college. The decision was
later rescinded, and Richert appeared in three episodes of season five and then returned as a series regular in season six and seven.
</item 3>

<item 4>
Chasing Cars
The song was featured in the 2016 documentary Holy Hell about the 1980s West Hollywood cult Buddhafield and its allegedly manipulative and abusive leader. The
song plays on toward the end of the documentary as ex-members of the cult are seen dancing in a field and while crying. The song is referenced by Ed Sheeran in
his song ``All of the Stars ''. Grey's Anatomy Season 7, Episode 18,`` Song Beneath the Song'', featured characters singing ``Chasing Cars ''in a musical
episode.
</item 4>

<item 5>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 5>

<item 6>
Addicted (Ace Young song)
"Addicted" is Ace Young's second single, after his 2006 song "Scattered". "Addicted" is the first and only single from his self-titled 2008 CD. The song was
written by Desmond Child and Andreas Carlsson, who was part of the team who wrote for the Backstreet Boys. It was produced by Desmond Child.
</item 6>

<item 7>
Saturday Night Live (season 5)
To keep the show going, Lorne Michaels upgraded many of the show's writers to featured cast member status: Peter Aykroyd (Dan's brother), Jim Downey, Brian
Doyle-Murray (Bill's brother), Don Novello, Tom Schiller and Alan Zweibel. Band leader Paul Shaffer also joined the cast, becoming the first person from the
"SNL" band to become a cast member. Harry Shearer joined the show as a featured cast member and was promoted to repertory status during the season.
</item 7>

<item 8>
Ex on the Beach (British TV series)
The seventh series of the show began on 20 June 2017. This series was filmed on location on the island of Bali in Indonesia. The series was confirmed on 26
February 2017. The cast members for the series were confirmed on 23 May 2017 which include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island
contestants Max Morley and Josh Ritchie, as well as Beauty School Cop Outs cast member Savannah Kemplay. Marty and Josh had previously appeared in the third and
sixth series of the show respectively.
</item 8>

<item 9>
Grey's Anatomy (season 13)
The thirteenth season of the American television medical drama Grey's Anatomy premiered on September 22, 2016, in the United States on the American Broadcasting
Company (ABC), and consisted of 24 episodes. The season was ordered on March 3, 2016, along with ABC's other shows. The season is produced by ABC Studios, in
association with ShondaLand Production Company and The Mark Gordon Company; the showrunner being Shonda Rhimes.
</item 9>

<item 10>
The Wire
The Wire Intertitle from season 2 Genre Crime drama Serial drama Created by David Simon Starring see List of The Wire characters Theme music composer Tom Waits
Opening theme ``Way Down in the Hole ''by The Blind Boys of Alabama (season 1) Tom Waits (season 2) The Neville Brothers (season 3) DoMaJe (season 4) Steve
Earle (season 5) Ending theme`` The Fall'' by Blake Leyh Country of origin United States Original language (s) English No. of seasons 5 No. of episodes 60 (list
of episodes) Production Executive producer (s) David Simon Robert F. Colesberry Nina Kostroff Noble Producer (s) Karen L. Thorson Ed Burns Joe Chappelle George
Pelecanos Eric Overmyer Location (s) Baltimore, Maryland Camera setup Single - camera Running time 55 -- 60 minutes 93 minutes (series finale) Production
company (s) Blown Deadline Productions HBO Distributor Warner Bros.
</item 10>

<item 11>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 11>

<item 12>
Madonna (entertainer)
Madonna's emergence occurred during the advent of MTV; Chris Nelson from The New York Times spoke of pop artists like Madonna saying, "MTV, with its almost
exclusively lip-synched videos, ushered in an era in which average music fans might happily spend hours a day, every day, watching singers just mouth the
words." The symbiotic relationship between the music video and lip-syncing led to a desire for the spectacle and imagery of the music video to be transferred to
live stage shows. He added, "Artists like Madonna and Janet Jackson set new standards for showmanship, with concerts that included not only elaborate costumes
and precision-timed pyrotechnics but also highly athletic dancing. These effects came at the expense of live singing." Thor Christensen of The Dallas Morning
News commented that while Madonna earned a reputation for lip-syncing during her 1990 Blond Ambition World Tour, she has subsequently reorganized her
performances by "stay[ing] mostly still during her toughest singing parts and [leaves] the dance routines to her backup troupe ... [r]ather than try to croon
and dance up a storm at the same time."
</item 12>

<item 13>
Don't Stop Believin'
``Do n't Stop Believin '''was recorded by the cast of American television series, Glee. It is the first single released from the soundtrack of the series, Glee:
The Music, Volume 1 and was performed on the first episode of the initial season,`` Pilot''. A portion of the song was performed again in the episode ``The
Rhodes Not Taken ''. A second version was performed by the cast in the first season's finale episode,`` Journey to Regionals'', for the glee club's Regionals
competition; it is included in the EP soundtrack, Glee: The Music, Journey to Regionals. A third version was performed by Lea Michele as Rachel Berry in the
nineteenth episode of the fourth season of the show, ``Sweet Dreams ''; it was released as a single April 23, 2013. A fourth version was performed in the 2014
episode`` New Directions''. The Glee arrangement was adapted from Petra Haden's version. The ``Regionals Version ''earned a nomination for Grammy Award for Best
Pop Performance by a Duo or Group with Vocals for the 2011 ceremony.
</item 13>

<item 14>
America's Got Talent
Acts then move on to a semifinal round, and even further rounds (such as a ``Top 8 ''or a`` Top 10'', depending on the season) through a series of weekly shows,
which trim the number of acts down each time based on a public vote. In the majority of seasons, judges have had no vote from the semifinals. All these rounds
culminate in a live final, which has consisted of anywhere from four to ten acts throughout the seasons. The act with the most votes is declared the winner,
given $1 million, and, since season three (2008), a chance to headline a show on the Las Vegas Strip.
</item 14>

<item 15>
Dancing with the Stars (American season 24)
Episode Air date Rating / Share (18 -- 49) Viewers (millions) 18 -- 49 rank (Weekly) DVR 18 -- 49 DVR Viewers (millions) Total 18 -- 49 Total Viewers ``Week 1:
Premiere ''March 20, 2017 2.1 7 12.09 6 (tied) N / A 2.18 N / A 14.27`` Week 2'' March 27, 2017 1.7 6 11.12 11 (tied) N / A N / A N / A N / A ``Week 3: Vegas
Night ''April 3, 2017 1.5 5 10.47 13 (tied) N / A N / A N / A N / A`` Week 4: Most Memorable Year Night'' April 10, 2017 1.6 6 10.31 6 (tied) N / A 1.85 N / A
12.16 5 ``Week 5: Disney Night ''April 17, 2017 1.
</item 15>

<item 16>
Ex on the Beach (British series 7)
The seventh series of Ex on the Beach, a British television programme is expected to begin on 20 June 2017 on MTV. The series was confirmed on 26 February 2017.
The group of cast for this series include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island contestants Max Morley and Josh Ritchie, as well as
Beauty School Cop Outs cast member Savannah Kemplay. Star of series five David Hawley also featured in this series. Marty and Josh had also previously appeared
in the third and sixth series of the show respectively.
</item 16>

<item 17>
The Needle and the Damage Done
``The Needle and the Damage Done ''is a song by Neil Young that describes the destruction caused by the heroin addiction of musicians he knew. Though not
specifically about him, the song was inspired by the heroin addiction of his friend and Crazy Horse bandmate Danny Whitten. It previews the theme of the
Tonight's the Night album that reflects Young's grief over the heroin overdose and death of both Whitten and Bruce Berry, a roadie for Young and Crazy Horse.
</item 17>

<item 18>
Don Draper
Don Draper Mad Men character Jon Hamm as Don Draper First appearance ``Smoke Gets in Your Eyes ''(1.01) Last appearance`` Person to Person'' (7.14) Created by
Matthew Weiner Portrayed by Jon Hamm Brandon Killham (Young Dick Whitman) Information Full name Donald Francis Draper Nickname (s) Don, Dick Aliases Richard
Whitman (birth name) Occupation Senior Partner and Creative Director, Sterling Cooper & Partners (season 6 -- present; End of Season 7 Part 1 for Creative
Director) Founding Partner, Sterling Cooper Draper Pryce (seasons 4 -- 6) Creative Director, Sterling Cooper (seasons 1 -- 3) Family Archibald Whitman
Evangeline Abigail Whitman (stepmother) Uncle Mac (stepfather) Spouse (s) Megan Calvet (1965 -- 1970) Betty Hofstadt (1953 -- 1964) Anna M. Draper (widow of
real Don Draper, div. 1953) Children Sally Beth Draper (daughter) Robert ``Bobby ''Draper (son) Eugene Scott Draper (son) Relatives Adam Whitman (half brother)
</item 18>

<item 19>
RuPaul's Drag Race (season 6)
RuPaul's Drag Race Season 6 Broadcast from February 24 (2014 - 02 - 24) -- May 19, 2014 (2014 - 05 - 19) Judges RuPaul Michelle Visage Santino Rice Host (s)
RuPaul Broadcaster Logo Competitors 14 Winner Bianca Del Rio Origin New York, NY Runner - up Adore Delano Courtney Act Chronology ◀ Season 6 ▶
</item 19>

<item 20>
Jacoby Shaddix
Shaddix served as the host of the MTV show "Scarred" for the entirety of the show's cycle, presenting both seasons and all 20 episodes of the show, which
spanned from April 10 to September 18, 2007. Shaddix would ultimately leave the show due to touring demands with Papa Roach. The name of the show was based on
the Papa Roach song "Scars".
</item 20>

<item 21>
Whose Line Is It Anyway? (American TV series)
Whose Line Is It Anyway? Genre Comedy Created by Dan Patterson Mark Leveson Presented by Drew Carey Aisha Tyler Starring Ryan Stiles Colin Mochrie Wayne Brady
Country of origin United States Original language (s) English No. of seasons 14 No. of episodes 314 (list of episodes) Production Running time 22 minutes
Production company (s) Hat Trick Productions Warner Bros. Television Angst Productions Warner Horizon Television Release Original network ABC (1998 -- 2004) ABC
Family (2005 -- 2007) The CW (2013 --) Picture format 4: 3 (ABC) HDTV 1080i (The CW) Original release August 5, 1998 (1998 - 08 - 05) -- present Chronology
Related shows Whose Line Is It Anyway? (UK TV series) External links Website
</item 21>

<item 22>
American Idol
A special tribute to Simon Cowell was presented in the finale for his final season with the show. Many figures from the show's past, including Paula Abdul, made
an appearance.
</item 22>

<item 23>
Ex on the Beach (British series 8)
The eighth series of Ex on the Beach, a British television programme was confirmed in August 2017 after it was reported that Geordie Shore cast member Marnie
Simpson had joined the show. With this it was announced that filming for the series had already begun.
</item 23>

<item 24>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 24>

<item 25>
Adewale Akinnuoye-Agbaje
Adewale Akinnuoye - Agbaje (/ ˌædeɪˈwɑːleɪ ˌækɪˈnuː. eɪ ɑː ɡˈbɑːdʒeɪ /; born 22 August 1967) is an English actor and former fashion model. He is best known for
his roles as Lock - Nah in The Mummy Returns, Nykwana Wombosi in The Bourne Identity, Mr. Eko on Lost, and Simon Adebisi on Oz. His more recent roles include
Malko in the fifth season of the HBO series Game of Thrones, providing the voice to the title character on the animated series Major Lazer, Dave Duerson in the
NFL biopic drama Concussion, and Killer Croc in Suicide Squad.
</item 25>

<item 26>
Don't Stop Believin'
A reprise of the Pilot version is featured in the 2015 episode`` 2009''.
</item 26>

<item 27>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 27>

<item 28>
Better Call Saul (season 4)
The first and second seasons mainly took place in 2002, with season three advancing the storyline to 2003. The fourth season also takes place mainly in 2003,
with the last three episodes taking place in 2004. In season four, Jimmy (Bob Odenkirk) and Kim (Rhea Seehorn) struggle to cope with Chuck's (Michael McKean)
death. Howard Hamlin (Patrick Fabian) believes that his decision to force Chuck out of HHM led to Chuck's death, and suffers with depression and disengagement
from work. Mike (Jonathan Banks) performs security inspections at Madrigal, disregarding the fact that his consulting contract was supposed to be only a paper
transaction. Gus (Giancarlo Esposito) has his suspicions about Nacho (Michael Mando) after Hector's (Mark Margolis) stroke. Nacho becomes a mole for Gus inside
the Salamanca organization. Gus hires an engineer and construction crew to begin construction of the meth ``superlab ''under the industrial laundry. Lalo
Salamanca (Tony Dalton) arrives to begin running the family's drug business.
</item 28>

<item 29>
Hell's Kitchen (American season 2)
Season 2 of Hell's Kitchen was cast during November 2005, started on June 12, 2006 and concluded on August 14, 2006. The winner was Heather West. Her prize was
the position of executive chef at the Red Rock Resort Spa and Casino in Las Vegas with a salary of $250,000, where she worked as chef at the Terra Rossa
Restaurant.
</item 29>

<item 30>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 30>

<item 31>
A Fistful of Alice
A Fistful of Alice is a live album by Alice Cooper. It was released in 1997, and was recorded the previous year at Sammy Hagar's Cabo Wabo club in Cabo San
Lucas, Mexico. Slash plays guitar for part of the album (returning the favor after Cooper guested on "The Garden from the 1991 Guns N' Roses album "Use Your
Illusion I") and Cooper says before the song "Desperado" that it was written about Jim Morrison, who died in 1971, the same year Cooper wrote the song. Also
featured in the album are Rob Zombie on vocals and Sammy Hagar on guitar. The only song from the show that has not been commercially released is the title track
from 1991's "Hey Stoopid". The last song, "Is Anyone Home?", is a studio recording recorded specifically for the album.
</item 31>

<item 32>
Die Hippie, Die
"Die Hippie, Die" is the second episode in the ninth season of the American animated television series "South Park". The 127th episode overall, it originally
aired on Comedy Central in the United States on March 16, 2005. In the episode, Cartman works to rid South Park from an infestation of hippies. The episode
parodies the 2003 film "The Core".
</item 32>

<item 33>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 33>

<item 34>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 34>

<item 35>
The Biggest Loser (season 5)
The Biggest Loser: Couples is the fifth season of the NBC reality television series "The Biggest Loser". The fifth season premiered on January 1, 2008 with ten
overweight couples competing for a cash prize of $250,000. This season featured Alison Sweeney as the host, with trainers Bob Harper and Jillian Michaels; all
three returning from season four.
</item 35>

<item 36>
Steven Adler
Steven Adler (born Michael Coletti; January 22, 1965) is an American musician. He is best known as the former drummer and co-songwriter of the hard rock band
Guns N' Roses, with whom he achieved worldwide success in the late 1980s. Adler was fired from Guns N' Roses over his heroin addiction in 1990, following which
he reformed his old band Road Crew and briefly joined BulletBoys, which both proved unsuccessful. During the 2000s, Adler was the drummer of the band Adler's
Appetite, and from 2012, he had held the same position in the band Adler. In early 2017, he declared that he has no intention to continue with the band and that
the band has now dissolved, with the reason being his lack of interest in performing during poorly attended concerts. He appeared on the second and fifth
seasons of the reality TV show "Celebrity Rehab with Dr. Drew", as well as on the first season of its spin-off "Sober House". He was inducted into the Rock and
Roll Hall of Fame in 2012 as a member of Guns N' Roses.
</item 36>

<item 37>
Camilla Luddington
Luddington has worked mainly in the United States. In February 2011, the Daily Mail described her as ``on the path to fame and fortune after being cast as
Catherine Middleton in William & Kate: The Movie, a TV movie about the relationship between Prince William and Catherine`` Kate ''Middleton. Luddington joined
the cast of the Showtime comedy - drama series Californication for its fifth season, playing a nanny. She also joined the cast of season five of the HBO vampire
drama True Blood, as Claudette Crane, a faerie. In July 2012, Luddington joined the cast of Grey's Anatomy as Dr. Jo Wilson in a recurring role. In June 2013 it
was announced that she would be a series regular from season ten onward. In October 2012, Camilla appeared on a Halloween special of E!'s popular fashion
programme, Fashion Police, alongside a panel of Joan Rivers, Kelly Osbourne, George Kotsiopoulos and Kris Jenner.
</item 37>

<item 38>
Adult contemporary music
Soft rock reached its commercial peak in the mid-to-late 1970s with acts such as Toto, England Dan & John Ford Coley, Air Supply, Seals and Crofts, America and
the reformed Fleetwood Mac, whose Rumours (1977) was the best-selling album of the decade. By 1977, some radio stations, like New York's WTFM and NBC-owned
WYNY, had switched to an all-soft rock format. By the 1980s, tastes had changed and radio formats reflected this change, including musical artists such as
Journey. Walter Sabo and his team at NBC brought in major personalities from the AM Band to the FM Band taking the format from a background to a foreground
listening experience. The addition of major radio stars such as Dan Daniel, Steve O'Brien, Dick Summers, Don Bleu and Tom Parker made it possible to fully
monetize the format and provide the foundation for financial success enjoyed to this day
</item 38>

<item 39>
Alive and Schticking
"Alive and Schticking" is the season premiere of the American television series "Will & Grace"s eighth season. It was written by Bill Wrubel and directed by
series producer James Burrows. The episode was broadcast live on NBC in the United States on September 29, 2005, and was performed twice by the actors that
evening for the East and West coasts. Alec Baldwin guest starred in "Alive and Schticking" and received an Emmy Award nomination for his performance.
</item 39>

<item 40>
Jane's Addiction
Jane's Addiction is an American rock band from Los Angeles, formed in 1985. The band consists of vocalist Perry Farrell, guitarist Dave Navarro, drummer Stephen
Perkins and bassist Chris Chaney.
</item 40>

<item 41>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 41>

<item 42>
American Idol
American Idol has traditionally released studio recordings of contestants' performances as well as the winner's coronation single for sale. For the first five
seasons, the recordings were released as a compilation album at the end of the season. All five of these albums reached the top ten in Billboard 200 which made
then American Idol the most successful soundtrack franchise of any motion picture or television program. Starting late in season five, individual performances
were released during the season as digital downloads, initially from the American Idol official website only. In season seven the live performances and studio
recordings were made available during the season from iTunes when it joined as a sponsor. In Season ten the weekly studio recordings were also released as
compilation digital album straight after performance night.
</item 42>

<item 43>
Shelby Corcoran
Shelby Corcoran is a recurring fictional character from the Fox musical comedy-drama series "Glee". Portrayed by actress Idina Menzel, Shelby was introduced in
the fourteenth episode of the show as the coach of Vocal Adrenaline, a rival show choir to New Directions, the show's primary musical group. Fans had lobbied
for Menzel to be cast as Rachel Berry's (Lea Michele) biological mother, due to the strong physical resemblance between Menzel and Michele. After it is revealed
that Shelby is, in fact, Rachel's biological mother, Shelby discloses that she had signed a contract that stated that she could not seek out her daughter until
she was eighteen. She tells Rachel that instead of trying to act like mother and daughter, they should just be grateful that they have met, and maintain their
distance.
</item 43>

<item 44>
Ex on the Beach (British series 8)
The eighth series of Ex on the Beach, a British television programme is expected to begin on 20 March 2018. The series was confirmed in August 2017. The cast
members for this series were confirmed on 20 February 2018, and includes Geordie Shore star Marnie Simpson as well as The X Factor contestant, and Stereo Kicks
and Union J singer Casey Johnson.
</item 44>

<item 45>
Getting Away with Murder (song)
ATV Unleashed" in 2005. A "clean" remix of the song called "Getting Away With... (Gran Turismo 4 Vrenna/Walsh Remix)" was featured in "Gran Turismo 4"; it was a
bit faster, had the heavily distorted guitars toned down, and had a backing whisper of the words "getting away" instead of "..with murder".
</item 45>

<item 46>
Walk on the Wild Side (Lou Reed song)
The lyrics, describing a series of individuals and their journeys to New York City, refer to several of the regular ``superstars ''at Andy Warhol's New York
studio, the Factory, namely Holly Woodlawn, Candy Darling, Joe Dallesandro, Jackie Curtis and Joe Campbell (referred to in the song by his nickname Sugar Plum
Fairy). Candy Darling was also the subject of Reed's earlier song for The Velvet Underground,`` Candy Says''.
</item 46>

<item 47>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 47>

<item 48>
Ex on the Beach (British series 9)
The ninth series of Ex on the Beach, a British television programme began on 15 August 2018, The series was confirmed at the end of the eighth series final
episode in May 2018. The cast members for this series were confirmed on 23 July 2018, and features former Made in Chelsea cast member Daisy Robins, as well as
The Valleys star Natalee Harris. The series was filmed in Tulum, Mexico at the luxury villa Playaakun. This series it was revealed that the exes would have more
power than ever before, as the ``Tablet of Terror ''continued to throw twists at them.
</item 48>

<item 49>
Ashes to Ashes (Star Trek: Voyager)
``Ashes to Ashes ''Star Trek: Voyager episode Episode no. Season 6 Episode 18 Directed by Terry Windell Story by Ronald Wilkerson Teleplay by Robert Doherty
Featured music Dennis McCarthy Production code 238 Original air date March 1, 2000 (2000 - 03 - 01) Guest appearance (s) Kim Rhodes - Lyndsay Ballard /
Jhet'laya Marley S. McClean - Mezoti Manu Intiraymi - Icheb Kurt Wetherill - Azan Cody Wetherill - Rebi Scarlett Pomers - Naomi Wildman Kevin Lowe - Q'Ret
Episode chronology ← Previous`` Spirit Folk'' Next → ``Child's Play ''List of Star Trek: Voyager episodes
</item 49>

<item 50>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 50>

<item 51>
List of How I Met Your Mother characters
Played by Britney Spears; appears in ``Ten Sessions ''and`` Everything Must Go''. Abby is Stella's receptionist. Very energetic and scatterbrained, she
developed an obsessive crush on Ted while he was pursuing Stella. Barney ended up sleeping with her. It was announced Spears would appear on the show in March
2008; most critics complimented her acting in ``Ten Sessions '', with Segel noting that she improvised a few`` really good'' lines. However, her scenes in
``Everything Must Go ''were described as`` rushed and awkward'', and her character as ``silly ''. An article in Bustle ranked her top in a list of guest stars
on How I Met Your Mother.
</item 51>

<item 52>
Thanks for Sharing
Set in New York City, "Thanks for Sharing" centers around three people undergoing a 12-step process to recover from their sexual addiction.
</item 52>

<item 53>
Bianca Lawson
In 2009, Lawson was cast as Shawna in The Secret Life of the American Teenager. That same year, she was cast in the CW television series The Vampire Diaries, as
witch Emily Bennett. In December 2009, she was cast as Maya St. Germain in the ABC Family series Pretty Little Liars, based on the book series by Sara Shepard.
She appeared in that show from June 2010 through August 2012. Since 2012, she has had a recurring role as Ms. Morell in the MTV television series Teen Wolf,
based on the original film from 1985. In 2014, Lawson had a recurring role as Eva in Witches of East End. In 2015, she was cast as series regular Talia Freeman
in season three of Rogue.
</item 53>

<item 54>
The Biggest Loser (season 16)
The Biggest Loser: Glory Days is the sixteenth season of The Biggest Loser which premiered on September 11, 2014 on NBC. Bob Harper and Dolvett Quince returned
as trainers, while Jillian Michaels decided to leave the show. There are two new trainers this season: Jessie Pavelka and Jennifer Widerstrom. This season, the
contestants are all former athletes including former National Football League players and Olympic Gold medalists. The contestants competed to win a $250,000
prize which was awarded to Toma Dobrosavljevic, the contestant with the highest percentage of weight loss.
</item 54>

<item 55>
Marla Adams
Marla Adams (born August 28, 1938; Ocean City, New Jersey) is an American television actress, best known for her roles as Belle Clemens on The Secret Storm,
from 1968 to 1974, and as Dina Abbott Mergeron on The Young and the Restless. As Belle Clemens, she was the show's reigning villainess for the last years of its
run, stopping at almost nothing to destroy the life of the show's leading heroine, Amy Ames. Like Vicky and Dorian later on One Life to Live, the two rivals
were at one time related through marriage. As Dina Abbott on The Young and the Restless from 1983 to 1986, in 1991 and again in 1996, she caused major
disruptions in the lives of her three children and ex-husband John Abbott and his wife Jill. She reprised her role as Dina for three episodes on The Young and
the Restless in 2008 when Katharine Chancellor was presumed dead. In May 2017, Adams returned to The Young and the Restless. The following March, Adams'
performance garnered her an Emmy Nomination for Best Supporting Actress.
</item 55>

<item 56>
Adult contemporary music
A notable pattern that developed during the 2000s and 2010s has been for certain pop songs to have lengthy runs on AC charts, even after the songs have fallen
off the Hot 100. Adrian Moreira, senior vice president for adult music for RCA Music Group, said, "We've seen a fairly tidal shift in what AC will play". Rather
than emphasizing older songs, adult contemporary was playing many of the same songs as top 40 and adult top 40, but only after the hits had become established.
An article on MTV's website by Corey Moss describes this trend: "In other words, AC stations are where pop songs go to die a very long death. Or, to optimists,
to get a second life."
</item 56>

<item 57>
Thrill of a Lifetime
Thrill of a Lifetime is a television reality series (before that term was coined) created by Sidney M. Cohen (who also directed many of the episodes) and Willie
Stein. It was telecast from 1981 to 1988 in Canada on the CTV network. "Thrill of a Lifetime" gave viewers the chance to live their dreams, with thrills ranging
from daredevil adventures to the romantic. The program was hosted by Doug Paulson, with Teri Austin joining as co-host later in its run. One of the program's
more notable episodes was in its first season, when it arranged for an aspiring model named Shannon Tweed to pose for Playboy, which led to her becoming 1982's
Playmate of the Year and launching an acting career.
</item 57>

<item 58>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 58>

<item 59>
Drugs, Inc.
Drugs, Inc. is an American documentary style television series on the National Geographic Channel that explores global narcotics production and trafficking. The
series features drug dealers, recreational users, and addicts, as well as professionals in the fields of substance abuse, drug rehabilitation, and criminal
justice.
</item 59>

<item 60>
The Anatomy of Addiction
The Anatomy of Addiction is the second and final studio album by the experimental rock band God, released on 5 May 1994 by Big Cat Records.
</item 60>

<item 61>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 61>

<item 62>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 62>

<item 63>
Psychology of Addictive Behaviors
Psychology of Addictive Behaviors is a peer-reviewed academic journal of the American Psychological Association that publishes original articles related to the
psychological aspects of addictive behaviors 8 times a year. The current editor-in-chief is Nancy M. Petry (University of Connecticut School of Medicine).
</item 63>

<item 64>
Dancing with the Stars (American season 24)
2017 1.8 6 11.18 2 (tied) N / A 1.95 N / A 13.15 6`` Week 6: Boy Bands vs. Girl Groups Night'' April 24, 2017 1.6 6 10.35 7 N / A N / A N / A N / A 7 ``Week 7:
A Night at the Movies Night ''May 1, 2017 1.6 6 10.31 8 (tied) N / A N / A N / A N / A 8`` Week 8: Quarterfinals'' May 8, 2017 1.5 6 9.95 10 (tied) N / A N / A
N / A N / A 9 ``Week 9: Semifinals ''May 15, 2017 1.5 5 10.07 7 (tied) N / A N / A N / A N / A 10`` Week 10: The Finals'' May 22, 2017 1.
</item 64>

<item 65>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 65>

<item 66>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 66>

<item 67>
The X Factor (British series 7)
They were safe each week, never once being in the bottom two. For weeks 8 and 9, they performed ``Summer of 69 ''and`` You Are So Beautiful'' in week 8 and
``Only Girl (in the World) ''and`` Chasing Cars'' in week 9. They were safe both times, making it to the final live show, being the first ever manufactured
group to do so. In week 10, they performed ``Your Song ''. After performing`` Torn'' in the final, One Direction finished in third place behind runner - up
Rebecca Ferguson and winner Matt Cardle.
</item 67>

<item 68>
Shelby Corcoran
Shelby Corcoran is a recurring fictional character from the Fox musical comedy - drama series Glee. Portrayed by actress Idina Menzel, Shelby was introduced in
the fourteenth episode of the show as the coach of Vocal Adrenaline, a rival show choir to New Directions, the show's primary musical group. Fans had lobbied
for Menzel to be cast as Rachel Berry's (Lea Michele) biological mother, due to the strong physical resemblance between Menzel and Michele. After it is revealed
that Shelby is, in fact, Rachel's biological mother, Shelby discloses that she had signed a contract that stated that she could not seek out her daughter until
she was eighteen. She tells Rachel that instead of trying to act like mother and daughter, they should just be grateful that they have met, and maintain their
distance.
</item 68>

<item 69>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 69>

<item 70>
Melissa & Joey
Melissa & Joey Genre Sitcom Created by David Kendall Bob Young Starring Melissa Joan Hart Joey Lawrence Taylor Spreitler Nick Robinson Theme music composer Joey
Lawrence & Matthew Gerrard Opening theme ``Stuck With Me '', performed by Joey Lawrence Composer (s) Danny Lux Michael Reola Country of origin United States
Original language (s) English No. of seasons No. of episodes 104 (list of episodes) Production Executive producer (s) David Kendall Bob Young Melissa Joan Hart
Joey Lawrence Paula Hart John Ziffren Seth Kurland Producer (s) Ken Ornstein Sarah Jane Cunningham Suzie V. Freeman David Hartle Brenda Hsueh Camera setup
Multi-camera Running time 22 minutes Production company (s) Hartbreak Films JL Veritas ABC Family Original Productions Distributor Disney -- ABC Domestic
Television Release Original network ABC Family Picture format HDTV 1080i Audio format Dolby Digital 5.1 Original release August 17, 2010 (2010 - 08 - 17) --
August 5, 2015 (2015 - 08 - 05) External links Official website freeform.go.com/shows/melissa-joey
</item 70>

<item 71>
Stayin' Alive
The music video for the song is of a completely different concept from Saturday Night Fever. It depicts the group singing the song on an abandoned subway
terminal set at MGM Studios, directly adjacent to the one where Sgt. Pepper's Lonely Hearts Club Band was being filmed at the same time. This set featured
buildings and a train station, among others.
</item 71>

<item 72>
Dancing with the Stars (American season 24)
2017 1.8 7 10.54 5 (tied) N / A N / A N / A N / A 11 ``Week 10: Season Finale ''May 23, 2017 1.4 5 8.91 7 N / A N / A N / A N / A
</item 72>

<item 73>
The Sopranos (season 6)
The sixth and final season of the HBO drama series "The Sopranos" was broadcast in two parts, the first beginning on March 12, 2006 and ending after twelve
episodes on June 4, 2006. The first of the final nine episodes premiered on April 8, 2007 with the series finale airing on June 10, 2007. The season was
initially meant to consist of twenty episodes, but creator David Chase asked for one more to properly round out the story. The first part was released on DVD in
region 1 on November 7, 2006, and on Blu-ray on December 19, 2006. The second part was released on DVD and Blu-ray on October 23, 2007.
</item 73>

<item 74>
The Challenge (TV series)
The Challenge (originally known as Road Rules: All Stars, followed by Real World / Road Rules Challenge) is a reality game show on MTV that is spun off from the
network's two reality shows, Real World and Road Rules. It features alumni from these two shows, in addition to first - time cast members called 'Fresh Meat',
alumni from Are You the One?, and relatives of these cast members called 'Bloodlines', competing against one another for a cash prize. The Challenge is
currently hosted by T.J. Lavin. The series premiered on June 1, 1998. The title of the show was originally Road Rules: All Stars before it was renamed Real
World / Road Rules Challenge by the show's 2nd season, then later abridged to simply The Challenge by the show's 19th season. The series initially used no hosts
but instead a former cast member who had been kicked off his or her season, providing assignments as ``Mr. ''or`` Ms. Big'' (David ``Puck ''Rainey, David
Edwards, and Gladys Sanabria served this role).
</item 74>

<item 75>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 75>

<item 76>
McLeod's Daughters (season 5)
In the fifth season finale, Tess has a recurring dream about Nick. Meanwhile, Stevie tries to put off her feelings about Alex, but ca n't do it anymore, so she
goes to lay it on the line. Alex and Sandra, however, suffer from Harry's dismissal of them and the moving on Nick, and the two end up in the shack Harry wants
renovated to lure Sally back. The shack catches on fire and Stevie is there to save them, but the timing for Alex is n't right for Stevie to tell him her
feelings. And, Jodi gets the DNA results back - she is Jack McLeod's daughter, but when she goes to tell Tess, Tess is sleeping. The two do not notice that
Nick's watch has started to tick again.
</item 76>

<item 77>
Jersey Shore (TV series)
Jersey Shore is an American reality television series which ran on MTV from December 3, 2009 to December 20, 2012 in the United States. The series follows the
lives of eight housemates spending their summer at the Jersey Shore in the U.S. state of New Jersey. Season 2 followed the cast escaping the cold northeast
winter to Miami Beach, Florida, with Season 3 returning to the Jersey Shore. The fourth season, filmed in Italy, premiered on August 4, 2011. The show returned
for a fifth season, at Seaside Heights, New Jersey on January 5, 2012. The fifth - season finale aired on March 15, 2012. On March 19, 2012, MTV confirmed that
the series would return for their sixth season. On August 30, 2012, MTV announced that the Jersey Shore would end after the sixth season, which premiered on
October 4. The series finale aired on December 20, 2012.
</item 77>

<item 78>
Twenty Vicodin
"Twenty Vicodin" is the eighth season premiere episode of the American television medical drama series "House" and the 156th overall episode of the series. It
aired on Fox on October 3, 2011. The episode introduces a new regular cast member to the series, Odette Annable, who plays Dr. Jessica Adams. Jaleel White, who
played Steve Urkel on the ABC show "Family Matters", makes a guest appearance in the episode. In the episode, the storyline picks up eleven months after the
season seventh finale with House in prison.
</item 78>

<item 79>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 79>

<item 80>
American Idol
David Archuleta's performance of John Lennon's "Imagine" was considered by many as one of the best of the season. Jennifer Lopez, who was brought in as a judge
in season ten, called it a beautiful song-moment that she will never forget. Jason Castro's semi-final performance of "Hallelujah" also received considerable
attention, and it propelled Jeff Buckley's version of the song to the top of the Billboard digital song chart. This was the first season in which contestants'
recordings were released onto iTunes after their performances, and although sales information was not released so as not to prejudice the contest, leaked
information indicated that contestants' songs frequently reached the top of iTunes sales charts.
</item 80>

<item 81>
Adam-12
The personal lives of Malloy and Reed come up on occasion, and are always tied into their duties. Malloy is a bachelor who has at least two girlfriends during
the course of the series (the last being Judy (Aneta Corsaut)), while Reed is married to a woman named Jean (played by several actresses including Kristin
Nelson) and later becomes a father.
</item 81>

<item 82>
America's Got Talent
During the live shows, a group of acts ranging from only a Top 20 (season two), to as many as 60, compete for viewers' and judges' votes. In the first season,
the judges could not end an act's performance, but could either ``check ''or`` X'' the performance during their critique. Since season two (2007), judges have
been able to end an act's performance early, and the ``check ''was removed. Generally, acts each perform first in a live round consisting of a series of
quarterfinals. In seasons with YouTube auditions, the round of live judging of YouTube finalists takes place then, as part of these quarterfinals. Then there
may be additional shows for`` Wild Card'' acts -- acts that one or more of the judges select to be given one more chance for audience vote despite previous
elimination. From these shows, the existing group is narrowed through votes by the public and / or the judges (depending on the season).
</item 82>

<item 83>
Legally Blonde: The Musical – The Search for Elle Woods
The winner of the show, Bailey Hanks, in addition to being cast in the role, was given the opportunity to record her own single of the musical's first - act
closer, ``So Much Better ''. The show concluded on July 21, 2008. Autumn Hurlbert was the runner up. She served as Hanks' understudy and performed in the
ensemble of the show (replacing Becky Gulsvig who left to join the tour). Bundy's last performance in the musical was on July 20, 2008. Hanks began performances
on July 23, 2008 and remained with the show until it closed on October 19, 2008.
</item 83>

<item 84>
Adult contemporary music
While most artists became established in other formats before moving to adult contemporary, Michael Bublé and Josh Groban started out as AC artists. Throughout
this decade, artists such as Nick Lachey, James Blunt, John Mayer, Bruno Mars, Jason Mraz, Kelly Clarkson, Adele, Clay Aiken and Susan Boyle have become
successful thanks to a ballad heavy sound. Much as some hot AC and modern rock artists have crossed over into each other, so too has soft AC crossed with
country music in this decade. Country musicians such as Faith Hill, Shania Twain, LeAnn Rimes and Carrie Underwood have had success on both charts.
</item 84>

<item 85>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 85>

<item 86>
Getting Away with Murder (song)
"Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the
sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's
previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery
which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song
is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in
2005.
</item 86>

<item 87>
Live at Memory Lane
Live at Memory Lane is a live album by jazz cornetist Nat Adderley released on the Atlantic label featuring performances by Adderley's Quintet with Joe
Henderson, Joe Zawinul, Victor Gaskin, and Roy McCurdy.
</item 87>

<item 88>
I Am Unicorn
"I Am Unicorn" is the second episode of the third season of the American musical television series "Glee", and the forty-sixth overall. The episode was written
by series co-creator Ryan Murphy, directed by series co-creator Brad Falchuk, and first aired on September 27, 2011 on Fox in the United States. It features the
return of Shelby Corcoran (Idina Menzel) to the show to direct a rival glee club at William McKinley High even while New Directions, the current club, is having
trouble recruiting members. Shelby also wants Quinn (Dianna Agron) and Puck (Mark Salling), the biological parents of her adopted daughter Beth, to be a part of
Beth's life. The director of New Directions, Will Schuester (Matthew Morrison) sets up a "booty camp" for the less capable dancers in the club, and auditions
for the school musical, "West Side Story", begin.
</item 88>

<item 89>
Cheaters
As of October 2016, Cheaters has started its seventeenth season. On June 2 2018 longtime Cheaters detective Detective Gomez posted on his YouTube page that they
will be filming new episodes of Cheaters and will begin to show new episodes in September 2018 after a long hiatus.
</item 89>

<item 90>
Burn It Black
Burn It Black is the first full-length studio album of the American rock band Injected. It was produced by Butch Walker and released on February 26, 2002 on
Island Records.
</item 90>

<item 91>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 91>

<item 92>
EastEnders
As of May 2018, Adam Woodyatt, Gillian Taylforth and Letitia Dean are the only members of the original cast remaining in the show, in their roles of Ian Beale,
Kathy Beale and Sharon Watts respectively. Ian Beale is the only character to have appeared continuously from the first episode without officially leaving, and
is the longest - serving character in EastEnders. Dot Cotton is the longest - serving female character in the show having served since 1985, whilst Pat Butcher
is the longest - serving former character, appearing from 1986 until 2012.
</item 92>

<item 93>
American Idol
Idol Gives Back is a special charity event started in season six featuring performances by celebrities and various fund-raising initiatives. This event was also
held in seasons seven and nine and has raised nearly $185 million in total.
</item 93>

<item 94>
A Piñata Named Desire
"A Piñata Named Desire" is the eleventh episode of the sixth season of the animated comedy series "American Dad!". It first aired on Fox in the United States on
February 13, 2011. This episode mainly centers on Roger and Stan, who begin to experience tensions growing against each other for the dominant figure in the
house. Roger becomes tired of Stan's stance as the authoritarian figure of the house, and he challenges Stan's leadership qualities. Stan insists that he is
better at Roger at everything, and he tells him that he has a mission that involves acting. Unknown to Stan, Roger spies on him, only to find out that Stan is a
terrible actor. Roger later boasts to the house that he is a better actor than Stan, but he eventually teaches him to improve his acting skills. Meanwhile,
Steve and his friends plan to throw their last slumber party together.
</item 94>

<item 95>
Angel (Sarah McLachlan song)
``Angel ''is a song by Canadian singer - songwriter Sarah McLachlan about the heroin overdose death of Jonathan Melvoin (1961 - 1996), the Smashing Pumpkins
touring keyboard player. as McLachlan explained on VH1 Storytellers. The song first appeared on Surfacing, the Canadian singer's 1997 album. It is sometimes
mistitled as`` In the Arms of an Angel'' or ``Arms of the Angel ''.
</item 95>

<item 96>
Perfect Night: Live in London
Perfect Night: Live in London is an acoustic live album by Lou Reed recorded during the Meltdown '97 festival. It includes a version of the Velvet Underground's
"I'll Be Your Mirror", originally sung by Nico. The album includes two songs, "Talking Book" and "Into The Divine" from the 1996 play "Time Rocker" Lou's
collaboration with Robert Wilson (direction and design), and Darryl Pinckney (text). The cover photograph was taken by Timothy Greenfield-Sanders. In Australia,
the 2-CD tour edition of Reed's album "Ecstasy" included "Perfect Night" as the second disc.
</item 96>

<item 97>
Adult contemporary music
Another format, rhythmic AC, in addition to playing all the popular hot and soft AC music, past and present, places a heavy emphasis on disco as well as 1980s
and 1990s dance hits, such as those by Amber, C&C Music Factory and Black Box, and includes dance remixes of pop songs, such as the Soul Solution mix of Toni
Braxton's "Unbreak My Heart".
</item 97>

<item 98>
Yes/No (Glee)
``Yes / No ''is the tenth episode of the third season of the American musical television series Glee, and the fifty - fourth overall. Written by Brad Falchuk
and directed by Eric Stoltz, the episode aired on Fox in the United States on January 17, 2012. It contains the revelation of an elopement, and two marriage
proposals, including the proposal by Will Schuester (Matthew Morrison) to Emma Pillsbury (Jayma Mays).
</item 98>

<item 99>
A (Pretty Little Liars)
After the revelation of Mona Vanderwaal as the first and original ``A '', she began receiving visits from someone, known as Red Coat, who offered her a
partnership and together they built up the`` A-Team''. The team had many members but disbanded after the season three finale and Big A began working with a
single ally. The identity of the second ``A '', Red Coat, and the leader of the`` A-Team'' was revealed to be CeCe Drake, while her ally that donned the Black
Widow and other Red Coat disguise was revealed to be Sara Harvey. Five years later, a new mysterious entity arises and begins using Emojis to communicate but
later baptizes themselves as ``A.D. '', while the Liars refer to the anonymous figure as Uber A. Then, in the Series Finale,`` A.D.'' reveals themselves to be
Alex Drake, the twin sister of Spencer.
</item 99>
=== END ITEM id=42dacdb0045efe23 ===
