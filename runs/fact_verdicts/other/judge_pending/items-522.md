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

This file has 5 items.

=== ITEM id=ff035f82ad3d184f ===
Gold sentences and facts:
Sentence 0: Javier Alberto Frana (born 25 December 1966) is a former tennis player from Argentina and current tennis commentator for ESPN Latin America.
  Fact 0.0: Javier Alberto Frana was born on 25 December 1966.
  Fact 0.1: Javier Alberto Frana is a former tennis player.
  Fact 0.2: Javier Alberto Frana is from Argentina.
  Fact 0.3: Javier Alberto Frana is a current tennis commentator.
  Fact 0.4: Javier Alberto Frana is a tennis commentator for ESPN Latin America.
Sentence 1: Thomaz Koch (born May 11, 1945 in Porto Alegre), is a left-handed former tennis player from Brazil, who was a quarter-finalist at the French Open, Wimbledon and the U.S. National Championships.
  Fact 1.0: Thomaz Koch was born on May 11, 1945.
  Fact 1.1: Thomaz Koch was born in Porto Alegre.
  Fact 1.2: Thomaz Koch is a left-handed former tennis player.
  Fact 1.3: Thomaz Koch is from Brazil.
  Fact 1.4: Thomaz Koch was a quarter-finalist at the French Open.
  Fact 1.5: Thomaz Koch was a quarter-finalist at Wimbledon.
  Fact 1.6: Thomaz Koch was a quarter-finalist at the U.S. National Championships.

Retrieved items:
<item 1>
Carlos Fernandes (tennis)
At Roland Garros 1962, Fernandes lost to Lundquist in round two.

 At Wimbledon he lost in round one to Neale Fraser's brother John.

 At 1963 French Open he lost in round one to Christian Duxin.

 In round one of Wimbledon he led a young Arthur Ashe by two sets to 0, but lost in five sets.

 At Wimbledon 1964 he lost in round two to Gene Scott.

 An ankle injury in 1964 took its' toll and Fernandes played less after that.

 As Open tennis arrived, Fernandes was reaching the end of his career.

 He lost in round one of 1968 French Open to Bernard Montrenaud.

 At Wimbledon he lost in round one to Mike Sangster.
</item 1>

<item 2>
1996 Nottingham Open – Singles
Javier Frana was the defending champion but lost in the first round to Marc-Kevin Goellner.
</item 2>

<item 3>
Luke Zachrich
Luke Zachrich (born October 1, 1981) is an American mixed martial artist and former professional boxer who formerly competed in the Middleweight division of the
Ultimate Fighting Championship A professional mixed martial arts competitor since 2006, Zachrich was a member of Team Forrest on the seventh season of The
Ultimate Fighter, and has also fought for King of the Cage, Xtreme Fighting Organization, Bellator, and Ultimate Victory Challenge, the latter of which he was
the inaugural Middleweight Champion.
</item 3>

<item 4>
1993 ATP Buenos Aires – Doubles
Pablo Albano and Javier Frana were the defending champions, but lost in the quarterfinals this year.
</item 4>

<item 5>
1996 Abierto Mexicano de Tenis – Doubles
Javier Frana and Leonardo Lavalle were the defending champions but lost in the first round to Luis Lobo and Javier Sánchez.
</item 5>

<item 6>
1994 Movistar Open – Singles
Javier Frana was the defending champion but lost in the quarterfinals to Alberto Berasategui.
</item 6>

<item 7>
Franz Josef Och
Franz Josef Och (November 2, 1971) is a German computer scientist.

 He is currently working at Grail (an Illumina company) as Head of Data Science.

 Prior to this he was Chief Data Scientist at Human Longevity Inc., and earlier worked for Google as a Distinguished Research Scientist and head of machine
translation based at Google's Mountain View, California, headquarters south of San Francisco.
</item 7>

<item 8>
1993 Movistar Open – Singles
Javier Frana defeated Emilio Sánchez 7–5, 3–6, 6–3 to win the 1993 Movistar Open singles competition.
</item 8>

<item 9>
Javier Frana
Javier Alberto Frana (born 25 December 1966) is a former tennis player from Argentina and current tennis commentator for ESPN Latin America.
</item 9>

<item 10>
Kevin Mayer
Kevin Mayer (] , ] or ] , born 10 February 1992) is a French athlete specializing in combined events.

 A native of Drôme in southeast France, Mayer excelled in combined events from a young age; highlights from his youth career include winning gold medals in the
octathlon at the 2009 World Youth Championships and in the decathlon at the 2010 World Junior Championships and at the 2011 European Athletics Junior
Championships, establishing a new national junior record at the latter.
</item 10>

<item 11>
Augustus Nicodemus Lopes
"The Rev. Dr." Augustus Nicodemus Gomes Lopes, born in Paraíba, Brazil, is a Presbyterian minister, Calvinist theologian, writer and professor.

 He was Chancellor of Mackenzie Presbyterian University from 2003 to 2013.

 He is considered one of the greatest Brazilian conservative theologians.

 He is married to Hendrika Hermina Schalkwijk Lopes and has four children.
</item 11>

<item 12>
Paulo Borrachinha
Paulo Henrique Costa (born April 21, 1991), better known as Paulo Borrachinha, is a Brazilian mixed martial artist currently competing in the Middleweight
division of the Ultimate Fighting Championship.

 In the day August 3 of 2017, Borracinha and the Clube Atlético Mineiro officialized institutional partnership.

 The agreement did not create a bond between the club and the athlete.

 The agreement allows the use of the athletic shield of Atlético in the training uniforms of the fighter, within the possibilities of his contract with the UFC.
</item 12>

<item 13>
1996 IPB Czech Indoor – Doubles
Jonas Björkman and Javier Frana was the defending champions but did not compete that year.
</item 13>

<item 14>
Thomaz Koch
Thomaz Koch (born May 11, 1945 in Porto Alegre), is a left-handed former tennis player from Brazil, who was a quarter-finalist at the French Open, Wimbledon and
the U.S. National Championships.
</item 14>

<item 15>
Carlos Fernandes (tennis)
Carlos Fernandes (1936-) is a retired Brazilian tennis player.

 He had a good all-round game with excellent passing shots and moved fast around the court.

 Fernandes had a reputation for being a charismatic ladies man.

 He later became a coach.

 He made his Grand Slam debut at Wimbledon 1957, losing in the opening round to Jorgen Ulrich.

 At Roland Garros in 1958, Fernandes lost in round one to Pierre Darmon.

 At Wimbledon he lost in round one to Butch Buchholz.

 At 1959 French Open, Fernandes lost in round three to Jacques Brichant.At Wimbledon he lost in round two to Neale Fraser.

 At French Open 1960, Fernandes lost in round three to Bobby Wilson and at Wimbledon lost in round two to Wolfgang Stuck.

 At 1961 French Open, Fernandes achieved his best Grand Slam singles result by beating Pierre Darmon and Bob Hewitt before losing to Jan-Erik Lundquist in the
quarter finals.

 He lost in round two of Wimbledon to Wilson.

 At Roland Garros 1962, Fernandes lost to Lundquist in round two.
</item 15>

<item 16>
Adam František Kollár
Adam František Kollár de Keresztén (German: "Adam Franz Kollar von Keresztén" , Hungarian: "kereszténi Kollár Ádám Ferenc" ; 1718–1783) was a Slovak jurist,
Imperial-Royal Court Councilor and Chief Imperial-Royal Librarian, a member of Natio Hungarica in the Kingdom of Hungary, a historian, ethnologist, an
influential advocate of Empress Maria Theresa's Enlightened and centralist policies.

 His advancement of Maria Theresa's status in the Kingdom of Hungary as its apostolic ruler in 1772 was used as an argument in support of the subsequent
Habsburg annexations of Galicia and Dalmatia.

 Kollár is also credited with coining the term "ethnology" and providing its first definition in 1783.

 Some authors see him as one of the earliest pro-Slovak, pro-Slavic, and pan-Slavic activists in the Habsburg Monarchy.
</item 16>

<item 17>
Laurent Manrique
Laurent Manrique (born March 30, 1966) is a French restaurateur and Michelin-starred chef.

 Currently overseeing projects in New York and San Francisco, Laurent has extensive professional experience in both locales.

 He was the Corporate Executive Chef of Aqua, an upscale seafood restaurant in San Francisco, where he earned 2 Michelin stars in 2006, the first time Michelin
came to the San Francisco Bay Area, and again in 2007 and 2008.

 Upon his departure in 2009, the restaurant lost its Michelin status.

 For several years, he has overseen the Cafe de la Presse, located on the corner of Bush Street and Grant Avenue, as well as two wine bars: Blanc et Rouge and
Rouge and Blanc.

 In New York, he recently opened Millesime, a seafood brasserie in the Carlton Hotel.
</item 17>

<item 18>
2010 Toray Pan Pacific Open – Doubles
Alisa Kleybanova and Francesca Schiavone were the defending champions.

 Both were present, but competed with different partners.Kleybanova competed with Hsieh Su-wei, but lost in the first round to Benešová and Záhlavová-Strýcová,
while Schiavone competed with Tathiana Garbin, however withdrew before their quarterfinal match against Lisa Raymond and Rennae Stubbs.
</item 18>

<item 19>
1995 Nottingham Open – Singles
Javier Frana defeated Todd Woodbridge 7–6, 6–3 in the final to secure the title.
</item 19>

<item 20>
Johannes Grenzfurthner
Johannes Grenzfurthner (] ; born 1975 in Vienna) is an award-winning Austrian artist, filmmaker, writer, actor, curator, theatre director and lecturer.

 He is known as the founder, conceptualist and artistic director of monochrom, an international art and theory group.

 Most of his artworks are labelled "monochrom".
</item 20>
=== END ITEM id=ff035f82ad3d184f ===

=== ITEM id=cf5aaf0d7f1b5002 ===
Gold sentences and facts:
Sentence 0: Lukas Rossi (born December 21, 1976) is a Canadian rock musician and was the winner of the CBS Television reality series "" - a televised audition contest to become lead singer of the hard rock supergroup "Rock Star Supernova".
  Fact 0.0: Lukas Rossi was born on December 21, 1976.
  Fact 0.1: Lukas Rossi is a Canadian rock musician.
  Fact 0.2: Lukas Rossi was the winner of a CBS Television reality series.
  Fact 0.3: That CBS Television reality series was a televised audition contest to become lead singer of the hard rock supergroup 'Rock Star Supernova'.
Sentence 1: Terry Alan Kath (January 31, 1946 – January 23, 1978) was an American musician and songwriter, best known as the original guitarist, one of the lead singers and founding members of the rock band Chicago.
  Fact 1.0: Terry Alan Kath was born on January 31, 1946.
  Fact 1.1: Terry Alan Kath died on January 23, 1978.
  Fact 1.2: Terry Alan Kath was an American musician.
  Fact 1.3: Terry Alan Kath was an American songwriter.
  Fact 1.4: Terry Alan Kath was best known as the original guitarist of the rock band Chicago.
  Fact 1.5: Terry Alan Kath was one of the lead singers of the rock band Chicago.
  Fact 1.6: Terry Alan Kath was a founding member of the rock band Chicago.

Retrieved items:
<item 1>
Rock &amp; Roll Over Tour
Rock and Roll Over Tour is a concert tour by the American hard rock group Kiss.

 It began November 24, 1976 (shortly after the release of the Rock and Roll Over album) and ended April 4, 1977.

 It was on this tour where the band performed for the first time at Madison Square Garden on 2/18/77 - a venue all four members of the band had long dreamed of
playing (February 18, 1977).

 The band also performed in Japan for the first time on this tour.

 They played Budokan Hall four nights in a row breaking the previous concert attendance record set by The Beatles.

 On December 12, 1976 Ace Frehley suffered a severe electrical shock on stage which delayed the concert.

 The delay lasted about fifteen minutes and then resumed; Ace was able to finish the show despite having lost feeling in one of his hands.

 Being inspired by the event, Ace wrote the song "Shock Me" which appeared on Kiss' next album release Love Gun (1977).

 It is the first Kiss song in which Ace sings lead vocals.
</item 1>

<item 2>
Lukas Rossi
Lukas Rossi (born December 21, 1976) is a Canadian rock musician and was the winner of the CBS Television reality series "" - a televised audition contest to
become lead singer of the hard rock supergroup "Rock Star Supernova".
</item 2>

<item 3>
Leonard Schrader
Leonard Schrader (November 30, 1943 – November 2, 2006) was an American screenwriter and director, most notable for his ability to write Japanese language films
and for his many collaborations with his brother, Paul Schrader.

 He earned an Academy Award Nomination for the screenplay he wrote for the film "Kiss of the Spider Woman".
</item 3>

<item 4>
Sandy Rothman
Sandy Rothman (born January 30, 1946, Miami, Florida) is a San Francisco Bay Area bluegrass multi-instrumentalist and record producer.

 He plays mandolin, dobro and banjo, and he also sings.

 Rothman was a friend and colleague of Grateful Dead bandleader Jerry Garcia, and a member of the Jerry Garcia Acoustic Band.

 He played bluegrass with Garcia and David Nelson as the Black Mountain Boys in 1964, and has played with Bill Monroe and his Blue Grass Boys, Earl Taylor, Red
Allen, Jimmie Skinner, Larry Sparks, the Kentucky Colonels, Country Joe McDonald, Kathy Kallick and Clarence White, among other musicians.

 He has been described as "one of the chief biscuits when and where bluegrass music is discussed, scribed, or performed in northern California."
</item 4>

<item 5>
Rock Star Supernova
Rock Star Supernova was a reality television-formed supergroup consisting of drummer Tommy Lee (Mötley Crüe), bassist Jason Newsted (ex-Metallica), guitarist
Gilby Clarke (ex-Guns N' Roses) and singer Lukas Rossi.

 The band was formed during the second season of the Rock Star Reality TV series which was called .
</item 5>

<item 6>
Roger Kitter
Roger Kitter (20 October 1949 – 3 January 2015) was an English actor best known for playing Captain Alberto Bertorelli in series 7 of the British sitcom TV
series "'Allo 'Allo!

".

 He had previously appeared weekly with Lulu throughout the 10-week run of her 1973 BBC1 series "It's Lulu".

 With Kaplan Kaye he also recorded a song "Chalk Dust – the Umpire Strikes Back" using the moniker 'The Brat'.

 Released on the Hansa label, it entered the UK Singles Chart on 10 July 1982; it reached a peak of number 19, and remained in the chart for 8 weeks.

 The song was a Top 10 hit in the Netherlands, Belgium and South Africa, and lampooned John McEnroe complaining about line calls in tennis ("The ball's in,
everyone can see that the ball's in!")

.

 He was also an impressionist, who provided the voice of Tommy Cooper in the Lego 'Kipper' advertisement.
</item 6>

<item 7>
Steve Augeri
Steve Augeri (born January 30, 1959) is an American rock singer best known for his work with Tall Stories, Tyketto, and Journey.
</item 7>

<item 8>
Terry Glaze
Terrence Lee Glaze (born November 29, 1964, Columbus), known as Terry Lee, is a Texas-raised singer and guitarist who is most known for his work in American
heavy metal bands Lord Tracy and Pantera.
</item 8>

<item 9>
Terry Ray (actor)
Terry Ray (born February 12, 1961) is an American actor, screenwriter, and producer.

 Some of his work includes "Gaydar" and "Cost of Living" (2009).

 Ray is the creator and writer of "here!

 TV"'s sitcom "From Here on OUT", the first original gay sitcom created by a gay network.

 Terry stars in the sitcom, along with Juliet Mills, Suzanne Whang and T.J. Hoban.

<br><br>Terry Ray's 1987 appearance on Scrabble (game show) is noted as number 3 in the "10 Great Gay Moments in Game Show History", after Charles Nelson Reilly
and Paul Lynde.

 In the same appearance, Terry was also named as one of the "5 Weirdest Game Show Contestants Ever", by Movieline.

<br><br>Terry’s first professional writing job was the stage performance “Hollywood Goes Classical" at the venerable Dorothy Chandler Pavilion starring Mickey
Rooney, Michael York, Dean Jones, Rhonda Fleming and several other classic film stars.
</item 9>

<item 10>
Howard Jones’s 1996 *Live Acoustic America* captures a sold-out Los Angeles show from a worldwide tour, featuring pared-back hits, album tracks, “Come
Together,” and percussionist Carol Steele. Jerry Garcia (1942–1995), Grateful Dead guitarist and vocalist, composed “Sugaree” with Robert Hunter for his 1972
solo album. *Garcia Plays Dylan* compiles 1973–95 live Dylan covers. Bluegrass musician Sandy Rothman
</item 10>

<item 11>
Luther Campbell
Luther Roderick Campbell (born December 22, 1960), also known as Luke Skyywalker and simply Luke, is an American record label owner, rap performer, promoter,
and actor.

 He is best known as a one-time member and leader of rap group 2 Live Crew, and star of his own short-lived show on VH1, "Luke's Parental Advisory".

 As a result of one of the group's songs, which used a parody of Roy Orbison's "Oh, Pretty Woman", Campbell was party to "Campbell v. Acuff-Rose Music, Inc.",
which was argued in front of the U.S. Supreme Court.
</item 11>

<item 12>
Steve Augeri is an American rock singer known for Tall Stories, Tyketto, and Journey. English multi-instrumentalist Steve Winwood performed with the Spencer
Davis Group, Traffic, and Blind Faith; his debut solo album reached UK No. 12, while two compilations document his work. His 1986 hit “Back in the High Life
Again” topped the US Adult Contemporary chart for three weeks. Pedal-steel guitarist Speedy West played with Jimmy Bryant and on recordings by Tennessee
</item 12>

<item 13>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 13>

<item 14>
Chicago’s “25 or 6 to 4,” written by Robert Lamm and sung by Peter Cetera, was recorded in 1969 and became the band’s first U.S. top-five hit; Terry Kath plays
its wah-wah guitar solo. Kath, Chicago’s founding guitarist, singer, and songwriter, also leads “Free” and “Brand New Love Affair” (first half) and sings
“Wishing You Were Here.” His final album was 1977’s *
</item 14>

<item 15>
Don Terry
Don Terry (born Donald Prescott Loker, 8 August 1902 – 6 October 1988) was an American film actor, best known for his lead appearances in B films and serials in
the 1930s and early 1940s.

 His best known role is probably playing the recurring character of Naval Commander Don Winslow in Universal Pictures serials of the early 1940s, including "Don
Winslow of the Navy" (1942) and "Don Winslow of the Coast Guard" (1943).
</item 15>

<item 16>
Ian Schneider is an independent American director and screenwriter. Mary Sweeney, a longtime David Lynch collaborator, edited and produced *Twin Peaks*, *Lost
Highway*, *The Straight Story* and *Mulholland Drive*; she teaches at USC and chairs Film Independent. Angelo Badalamenti scored Lynch works and won a Grammy.
Brian Ralston, Nancy Schreiber and John Bailey are established composers/cinematographers; Bailey led the Motion Picture Academy. Jon Paul Puno is
</item 16>

<item 17>
Profiles span musicians across jazz, rock, metal, electronic, gospel, and pop. Robert Glasper has three Grammys; Carlos Santana, ten Grammys and a landmark
Latin-rock fusion career. Daron Malakian (System of a Down), Gaahl (Gorgoroth), Roy Khan (Kamelot), Toshi (X Japan), and Rivermaya’s former guitarist Perfecto
de Castro are noted rock figures. Relient K’s Matt Thiessen, electronic artists Greg Davis and
</item 17>

<item 18>
Mike Mattison
Mike Mattison is an American musician and vocalist of the Grammy Award-winning blues rock/soul group, the Tedeschi Trucks Band, as well as lead vocalist and
co-founder of the blues rock trio Scrapomatic.

 Mattison's vocal sound has been described as "strong," with an "expressive blues voice".

 As lead vocalist of Scrapomatic, he picked up a nomination for Minnesota Music Awards best male vocalist, and both he and co-founder Paul Olsen were also
nominated for best R&B Group.

 Mattison was previously the lead vocalist of the Grammy Award winning Derek Trucks Band and has been a main songwriter of all three bands.

 He is also an active essayist who publishes on music and poetry.

 Since 2013 Mattison and Ernest Suarez have edited “Hot Rocks: Songs and Verse,” an ongoing feature in Five Points: A Journal of Literature and Art.
</item 18>

<item 19>
Terry Kath
Terry Alan Kath (January 31, 1946 – January 23, 1978) was an American musician and songwriter, best known as the original guitarist, one of the lead singers and
founding members of the rock band Chicago.

 He has been praised by the band for his guitar skills and Ray Charles-influenced vocal style.
</item 19>

<item 20>
Ted Kooshian
Ted Kooshian (born October 8, 1961) is an American jazz pianist, keyboardist, and composer, who has performed with Aretha Franklin, Chuck Berry, Marvin
Hamlisch, Sarah Brightman, Il Divo, and Blood, Sweat, and Tears.

 Kooshian has played in many Broadway pit orchestras, and has been a member of the Ed Palermo Big Band since 1994.

 Originally from San Jose, California, Kooshian has been performing since the 1980s.
</item 20>
=== END ITEM id=cf5aaf0d7f1b5002 ===

=== ITEM id=4505c541f97de985 ===
Gold sentences and facts:
Sentence 0: Ladies ' singles at the XXIII Olympic Winter Games Venue Gangneung Ice Arena Gangneung , South Korea Dates 21 -- 23 February Competitors 30 from 20 nations Winning score 239.57 Medalists 01 ! Alina Zagitova Olympic Athletes from Russia 02 ! Evgenia Medvedeva Olympic Athletes from Russia 03 ! Kaetlyn Osmond Canada ← 2014 2022 →
  Fact 0.0: The Ladies' singles event was held at the XXIII Olympic Winter Games.
  Fact 0.1: The Ladies' singles event was held at the Gangneung Ice Arena in Gangneung, South Korea.
  Fact 0.2: The Ladies' singles event was held on 21 to 23 February.
  Fact 0.3: The Ladies' singles event had 30 competitors from 20 nations.
  Fact 0.4: The winning score in the Ladies' singles event was 239.57.
  Fact 0.5: Alina Zagitova of Olympic Athletes from Russia was the first-place medalist.
  Fact 0.6: Evgenia Medvedeva of Olympic Athletes from Russia was the second-place medalist.
  Fact 0.7: Kaetlyn Osmond of Canada was the third-place medalist.
  Fact 0.8: The navigation links point to the previous event in 2014 and the next event in 2022.
Sentence 1: The ladies ' single figure skating competition of the 2018 Winter Olympics was held at the Gangneung Ice Arena in Gangneung , South Korea . The short program was held on 21 February , and the free skating was held on 23 February .
  Fact 1.0: The ladies' single figure skating competition was held at the 2018 Winter Olympics.
  Fact 1.1: The ladies' single figure skating competition was held at the Gangneung Ice Arena in Gangneung, South Korea.
  Fact 1.2: The short program was held on 21 February.
  Fact 1.3: The free skating was held on 23 February.

Retrieved items:
<item 1>
Figure skating at the 2018 Winter Olympics – Ladies' singles
97 20 23 Ivett Tóth Hungary 150.43 53.22 23 97.21 23 24 Isadora Williams Brazil 144.18 55.74 17 88.44 24 Did not advance to free skating 25 Larkyn Austman
Canada N / A 51.42 25 N / A N / A 26 Diāna Ņikitina Latvia N / A 51.12 26 N / A N / A 27 Giada Russo Italy N / A 50.88 27 N / A N / A 28 Anita Östlund Sweden N
/ A 49.14 28 N / A N / A 29 Anna Khnychenkova Ukraine N / A 47.59 29 N / A N / A 30 Aiza Mambekova Kazakhstan N / A 44.40 30 N / A N / A References ( edit )
Jump up ^ `` Venues '' . www.pyeongchang2018.com/ . Pyeongchang 2018 Olympic Organizing Committee for the 2018 Winter Olympics .
</item 1>

<item 2>
Figure skating at the 2018 Winter Olympics – Ladies' singles
86 7.57 8.04 7.86 7.89 0.00 17 9 Bradie Tennell United States 128.34 65.41 62.93 7.93 7.68 7.79 7.93 8.00 0.00 15 10 Kim Ha - nul South Korea 121.38 67.03 54.35
6.96 6.46 7.00 6.68 6.86 0.00 11 Karen Chen United States 119.75 56.65 64.10 8.18 7.64 7.96 8.07 8.21 - 1.00 14 12 Mirai Nagasu United States 119.61 57.56 62.05
8.14 7.50 7.71 7.75 7.68 0.00 18 13 Elizabet Tursynbayeva Kazakhstan 118.30 60.50 58.80 7.39 7.11 7.
</item 2>

<item 3>
Figure skating at the 2018 Winter Olympics – Ladies' singles
Contents ( hide ) 1 Records 2 Qualification 3 Schedule 4 Results 4.1 Short program 4.2 Free skating 4.3 Overall 5 References Records ( edit ) See also : World
and Olympic records set at the 2018 Winter Olympics For a complete list of figure skating records , see list of highest scores in figure skating . The following
new best scores were set during this competition : Component Skaters Score Date Ref Short program Evgenia Medvedeva ( OAR ) 81.61 21 February 2018 Alina
Zagitova ( OAR ) 82.92 The Olympic Athletes from Russia set two subsequent world records in the short program on February 21 , with Evgenia Medvedeva scoring
81.61 and then Alina Zagitova scoring 82.92 ten minutes later . Qualification ( edit ) Main article : Figure skating at the 2018 Winter Olympics --
Qualification A total of 30 skaters qualified to compete in the event , with each country allowed to only enter a maximum of three .
</item 3>

<item 4>
Figure skating at the 2018 Winter Olympics – Ladies' singles
Figure skating at the 2018 Winter Olympics -- ladies ' singles - wikipedia Figure skating at the 2018 Winter Olympics -- ladies ' singles Jump to : navigation ,
search Ladies ' singles at the XXIII Olympic Winter Games Venue Gangneung Ice Arena Gangneung , South Korea Dates 21 -- 23 February Competitors 30 from 20
nations Winning score 239.57 Medalists 01 ! Alina Zagitova Olympic Athletes from Russia 02 ! Evgenia Medvedeva Olympic Athletes from Russia 03 ! Kaetlyn Osmond
Canada ← 2014 2022 → Figure skating at the 2018 Winter Olympics Qualification Singles men ladies Pairs mixed Ice dancing mixed Team event mixed The ladies '
single figure skating competition of the 2018 Winter Olympics was held at the Gangneung Ice Arena in Gangneung , South Korea . The short program was held on 21
February , and the free skating was held on 23 February .
</item 4>

<item 5>
Figure skating at the 2018 Winter Olympics – Ladies' singles
S. Classic Lombardia Trophy Autumn Classic Ondrej Nepela Trophy Nebelhorn Trophy Finlandia Trophy Minsk - Arena Ice Star Warsaw Cup Tallinn Trophy Golden Spin
of Zagreb Junior internationals ISU Junior Grand Prix Junior Grand Prix Final National championships Canada China Germany Japan Russia South Korea United States
Retrieved from `` https://en.wikipedia.org/w/index.php?title=Figure_skating_at_the_2018_Winter_Olympics_ -- _Ladies % 27_singles&oldid = 827594424 '' Categories
: Figure skating at the 2018 Winter Olympics Women 's events at the 2018 Winter Olympics Talk Contents About Wikipedia Čeština Deutsch Français 한국어 Italiano
Magyar Nederlands Norsk Polski Português Română Русский Suomi Türkçe Українська 中文 7 more Edit links This page was last edited on 25 February 2018 , at 17 : 06
. About Wikipedia
</item 5>

<item 6>
2018 Winter Olympics
The Gangneung Olympic Park will include the following four venues : Gangneung Hockey Centre -- ice hockey ( men competition ) Gangneung Curling Centre --
curling Gangneung Oval -- speed skating Gangneung Ice Arena -- short track speed skating and figure skating In addition , a stand - alone venue is located on
the grounds of Catholic Kwandong University : Kwandong Hockey Centre -- ice hockey ( women competition ) Sports ( edit ) The 2018 Winter Olympics will feature
102 events in 15 sports . Four new disciplines in existing sports will be introduced in Pyeongchang , including big air snowboarding , mixed doubles curling ,
mass start speed skating , and mixed team alpine skiing . For the first time since 1998 , the National Hockey League will not provide accommodations ( including
a break in the season for all teams during the Olympics ) to allow its players to participate in the men 's ice hockey tournament . The NHL 's decision stemmed
from their demands that the IOC cover the cost of insuring the NHL players who participate in the Games .
</item 6>

<item 7>
Figure skating at the 2018 Winter Olympics – Ladies' singles
25 55.13 52.12 6.50 6.29 6.61 6.54 6.64 - 1.00 19 Gabrielle Daleman Canada 103.56 45.81 61.75 8.00 7.64 7.39 7.93 7.64 - 4.00 16 20 Li Xiangning China 101.97
50.56 51.41 6.57 6.21 6.46 6.39 6.50 0.00 5 21 Emmi Peltonen Finland 101.86 46.41 56.45 7.14 6.79 7.00 7.07 7.29 - 1.00 8 22 Alexia Paganini Switzerland 101.00
50.94 50.06 6.43 6.00 6.29 6.32 6.25 0.00 23 Ivett Tóth Hungary 97.21 49.82 50.39 6.
</item 7>

<item 8>
Figure skating at the 2018 Winter Olympics – Ladies' singles
90 35.90 33.00 8.32 8.04 8.18 8.25 8.46 0.00 21 8 Choi Da - bin South Korea 67.77 37.54 30.23 7.75 7.29 7.68 7.5 7.57 0.00 24 9 Mirai Nagasu United States 66.93
37.24 30.69 8.04 7.36 7.61 7.68 7.68 - 1.00 20 10 Karen Chen United States 65.90 33.53 32.37 8.07 7.89 8.14 8.11 8.25 0.00 22 11 Bradie Tennell United States
64.01 35.50 29.51 7.57 7.25 7.25 7.43 7.39 - 1.00 12 Maria Sotskova Olympic Athletes from Russia 63.86 31.47 33.
</item 8>

<item 9>
Figure skating at the 2018 Winter Olympics – Ladies' singles
17 May 2016 . Retrieved 20 January 2018 . Jump up ^ `` Extract from ISU Communication 2097 '' . www.iceskating.org.uk/ . National Ice Skating Association ( UK )
. Retrieved 20 January 2018 . Jump up ^ Short program results Jump up ^ Free skating results Jump up ^ Final results Olympic champions in figure skating --
Ladies ' singles 1908 : Madge Syers ( GBR ) 1920 : Magda Julin ( SWE ) 1924 : Herma Szabo ( AUT ) 1928 : Sonja Henie ( NOR ) 1932 : Sonja Henie ( NOR ) 1936 :
Sonja Henie ( NOR ) 1948 : Barbara Ann Scott ( CAN ) 1952 : Jeannette Altwegg ( GBR ) 1956 : Tenley Albright ( USA ) 1960 : Carol Heiss ( USA ) 1964 : Sjoukje
Dijkstra ( NED ) 1968 : Peggy Fleming ( USA ) 1972 : Trixi Schuba ( AUT ) 1976 : Dorothy
</item 9>

<item 10>
Figure skating at the 2018 Winter Olympics – Ladies' singles
33 21 121.38 10 14 Nicole Rajičová Slovakia 175.19 60.59 13 114.60 15 15 Gabrielle Daleman Canada 172.46 68.90 7 103.56 19 16 Loena Hendrickx Belgium 171.88
55.16 20 116.72 14 17 Kailani Craine Australia 168.61 56.77 16 111.84 16 18 Nicole Schott Germany 168.46 59.20 14 109.26 17 19 Maé - Bérénice Méité France
159.92 53.67 22 106.25 18 20 Emmi Peltonen Finland 157.14 55.28 18 101.86 21 21 Alexia Paganini Switzerland 156.26 55.26 19 101.00 22 22 Li Xiangning China
154.43 52.46 24 101.97 20 23 Ivett Tóth Hungary 150.43 53.
</item 10>

<item 11>
Figure skating at the 2018 Winter Olympics – Ladies' singles
79 FS ( J ) : Sui Wenjing / Han Cong 118.54 Ice dance Total : Gabriella Papadakis / Guillaume Cizeron 207.20 SD : Papadakis / Cizeron 83.73 FD : Papadakis /
Cizeron 123.47 Total ( J ) : Rachel Parsons / Michael Parsons 164.83 SD ( J ) : R. Parsons / M. Parsons 67.88 FD ( J ) : R. Parsons / M. Parsons 97.54 See also
Progression of record scores Record technical and component scores Highest technical element scores Highest program component scores See also ( J ) Record
junior scores Progression of record scores ( J ) Record technical and component scores ( J ) Highest technical element scores ( J ) Highest program component
scores ( J ) 2017 -- 18 figure skating season Olympics Qualification Men 's singles Ladies ' singles Pair skating Ice dancing Team event ISU Championships
European Championships Four Continents Championships World Junior Championships World Championships ISU Grand Prix Rostelecom Cup Skate Canada International Cup
of China NHK Trophy Internationaux de France Skate America Grand Prix Final ISU Challenger Series U.S.
</item 11>

<item 12>
Figure skating at the 2018 Winter Olympics – Ladies' singles
21 49.82 50.39 6.32 6.29 6.21 6.39 6.29 - 3.00 6 24 Isadora Williams Brazil 88.44 38.39 51.05 6.43 6.18 6.36 6.43 6.50 - 1.00 12 * Evgenia Medvedeva finished at
higher place due to better program component score Overall ( edit ) The skaters were ranked according to their overall score . TP - Total points ; SP - Short
program ; FS - Free skating Rank Name Nation Total points SP FS 01 ! Alina Zagitova Olympic Athletes from Russia 239.57 82.92 156.65 02 ! Evgenia Medvedeva
Olympic Athletes from Russia 238.26 81.61 156.65 03 ! Kaetlyn Osmond Canada 231.02 78.87 152.15 Satoko Miyahara Japan 222.38 75.94 146.44 5 Carolina Kostner
Italy 212.
</item 12>

<item 13>
Figure skating at the 2018 Winter Olympics – Ladies' singles
24 quotas were handed out during the 2017 World Figure Skating Championships and the remaining six were given out at the 2017 CS Nebelhorn Trophy . Each country
decided the entry of its teams , and athletes winning the quota were not necessarily granted the right to compete . All athletes competing must have met the
minimum total elements score , which does not include component scores . For the short program this was 20.00 and the free skate 36.00 . Schedule ( edit ) All
times are ( UTC + 9 ) . Date Time Round 21 February 10 : 00 Short program 23 February 10 : 00 Free skating Results ( edit ) Short program ( edit ) The short
program was held on 21 February . Pl . Name Nation TSS TES PCS SS TR PE CH IN Ded StN Alina Zagitova Olympic Athletes from Russia 82.92 WR 45.30 37.62 9.36 9.18
9.64 9.43 9.43 0.00 28 Evgenia Medvedeva Olympic Athletes from Russia 81.61 43.
</item 13>

<item 14>
Figure skating at the 2018 Winter Olympics – Ladies' singles
TES - Technical Element Score ; PCS - Program Component Score SS - Skating Skills ; TR - Transitions ; PE - Performance / Execution CH - Choreography ; IN -
Interpretation ; Ded - Deduction ; StN - Starting Number Free skating ( edit ) The free skating was held on 23 February . Pl . Name Nation TSS TES PCS SS TR PE
CH IN Ded StN Evgenia Medvedeva Olympic Athletes from Russia * 156.65 * 79.18 * 77.47 * 9.57 9.43 9.82 9.71 9.89 0.00 24 Alina Zagitova Olympic Athletes from
Russia * 156.65 * 81.62 * 75.03 * 9.32 9.21 9.61 9.29 9.46 0.00 22 Kaetlyn Osmond Canada 152.15 76.50 75.65 9.50 9.21 9.57 9.39 9.61 0.00 23 Satoko Miyahara
Japan 146.
</item 14>

<item 15>
Figure skating at the 2018 Winter Olympics – Ladies' singles
Fleming ( USA ) 1972 : Trixi Schuba ( AUT ) 1976 : Dorothy Hamill ( USA ) 1980 : Anett Pötzsch ( GDR ) 1984 : Katarina Witt ( GDR ) 1988 : Katarina Witt ( GDR )
1992 : Kristi Yamaguchi ( USA ) 1994 : Oksana Baiul ( UKR ) 1998 : Tara Lipinski ( USA ) 2002 : Sarah Hughes ( USA ) 2006 : Shizuka Arakawa ( JPN ) 2010 : Yuna
Kim ( KOR ) 2014 : Adelina Sotnikova ( RUS ) 2018 : Alina Zagitova ( OAR ) Record scores in figure skating Combined total ( Total ) Short program ( SP ) Free
skating ( FS ) Short dance ( SD ) Free dance ( FD ) Juniors ( J ) Men Total : Yuzuru Hanyu 330.43 SP : Yuzuru Hanyu 112.72 FS : Yuzuru Hanyu 223.
</item 15>

<item 16>
2018 Winter Olympics
Moritz 1952 Oslo 1956 Cortina d'Ampezzo 1960 Squaw Valley 1964 Innsbruck 1968 Grenoble 1972 Sapporo 1976 Innsbruck 1980 Lake Placid 1984 Sarajevo 1988 Calgary
1992 Albertville 1994 Lillehammer 1998 Nagano 2002 Salt Lake City 2006 Turin 2010 Vancouver 2014 Sochi 2018 Pyeongchang 2022 Beijing 2026 TBD 2030 TBD Ancient
Olympic Games Intercalated Games 1906 Paralympic Games Youth Olympic Games Events at the 2018 Winter Olympics ( PyeongChang , South Korea ) Alpine skiing
Biathlon Bobsleigh Cross-country skiing Curling Figure skating Freestyle skiing Ice hockey men women Luge Nordic combined Short track speed skating Skeleton Ski
jumping Snowboarding Speed skating Nations at the 2018 Winter Olympics in Pyeongchang , South Korea Africa Eritrea Kenya Madagascar Morocco South Africa Togo
Americas Argentina Bermuda Bolivia Brazil Canada Chile Colombia Dominica Ecuador Mexico Peru Puerto Rico United States Asia China Hong Kong India Iran Japan
Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia
</item 16>

<item 17>
Figure skating at the 2018 Winter Olympics – Ladies' singles
38 75.94 146.44 5 Carolina Kostner Italy 212.44 73.15 6 139.29 5 6 Kaori Sakamoto Japan 209.71 73.18 5 136.53 6 7 Choi Da - bin South Korea 199.26 67.77 8
131.49 8 8 Maria Sotskova Olympic Athletes from Russia 198.10 63.86 12 134.24 7 9 Bradie Tennell United States 192.35 64.01 11 128.34 9 10 Mirai Nagasu United
States 186.54 66.93 9 119.61 12 11 Karen Chen United States 185.65 65.90 10 119.75 11 12 Elizabet Tursynbayeva Kazakhstan 177.12 58.82 15 118.30 13 13 Kim Ha -
nul South Korea 175.71 54.33 21 121.38 10 14 Nicole Rajičová Slovakia 175.
</item 17>

<item 18>
Figure skating at the 2018 Winter Olympics – Ladies' singles
86 31.47 33.39 8.46 8.21 8.21 8.46 8.39 - 1.00 30 13 Nicole Rajičová Slovakia 60.59 32.36 28.23 7.18 6.82 7.21 7.00 7.07 0.00 18 14 Nicole Schott Germany 59.20
31.62 27.58 6.96 6.61 7.07 6.86 6.96 0.00 17 15 Elizabet Tursynbayeva Kazakhstan 58.82 29.14 29.68 7.46 7.18 7.50 7.43 7.54 0.00 23 16 Kailani Craine Australia
56.77 30.36 26.41 6.61 6.32 6.71 6.57 6.79 0.00 13 17 Isadora Williams Brazil 55.74 29.83 25.
</item 18>

<item 19>
Figure skating at the 2018 Winter Olympics – Ladies' singles
Pyeongchang 2018 Olympic Organizing Committee for the 2018 Winter Olympics . Retrieved 26 December 2017 . ^ Jump up to : `` Schedule '' . Retrieved 6 January
2018 . Jump up ^ Start list ^ Jump up to : Bieler , Des ; Janes , Chelsea ( 21 February 2018 ) . `` Alina Zagitova tops Russian teammate Evgenia Medvedeva 's
world - record short program score '' . The Washington Post . ISSN 0190 - 8286 . Retrieved 21 February 2018 . ^ Jump up to : `` Russia 's Zagitova beats
Medvedeva 's short program world record at Olympics '' . TASS. 21 February 2018 . Retrieved 21 February 2018 . Jump up ^ `` Qualification Systems for XXIII
Olympic Winter Games , PyeongChang 2018 , Figure skating '' . International Skating Union ( ISU ) . 17 May 2016 . Retrieved 20 January 2018 .
</item 19>

<item 20>
Dancing on Ice
Jayne Torvill , Christopher Dean and Karen Barber returned to train the celebrities , with Phillip Schofield and Holly Willoughby returning as co-presenters .
Barber , Nicky Slater , Jason Gardiner and Robin Cousins returned for their fifth series on The Ice Panel . However , Ruthie Henshall did not return for her
third series on The Ice Panel and was replaced by singer Emma Bunton . In addition to the main show , there was also a new spin - off show called Dancing on Ice
Friday which gives viewers the insight to the training of the celebrities . It was presented by Ben Shephard and former contestant Coleen Nolan and broadcast
from 8 pm to 8.30 pm on Friday evenings on ITV . Cousins did not appear as a judge for weeks 6 and 7 due to commentary commitments for the Winter Olympics , so
Barber was temporary head judge during Cousins 's absence . Michael Ball took his place on 14 February and Angela Rippon filled in for him on 21 February .
</item 20>
=== END ITEM id=4505c541f97de985 ===

=== ITEM id=539a5e1e9dfe02e6 ===
Gold sentences and facts:
Sentence 0:  He appeared in 57 films between 1919 and 1932.
  Fact 0.0: The person described appeared in 57 films.
  Fact 0.1: The person described appeared in 57 films between 1919 and 1932.
Sentence 1:  He also directed 54 films between 1920 and 1933, including one Harry Langdon short, two of the Tay Garnett- penned comedies Stan Laurel made for Joe Rock, and fifteen of the earliest entries in the Edgar Kennedy "Average Man" series.
  Fact 1.0: The person described directed 54 films.
  Fact 1.1: The person described directed these films between 1920 and 1933.
  Fact 1.2: The person's directed films include one Harry Langdon short.
  Fact 1.3: The person's directed films include two of the Tay Garnett-penned comedies Stan Laurel made for Joe Rock.
  Fact 1.4: The person's directed films include fifteen of the earliest entries in the Edgar Kennedy "Average Man" series.
Sentence 2: John Scott Biddle (1925–2008) was a foremost yachting cinematographer and lecturer, establishing a film-making career that spanned more than forty years.
  Fact 2.0: John Scott Biddle lived from 1925 to 2008.
  Fact 2.1: John Scott Biddle was a foremost yachting cinematographer.
  Fact 2.2: John Scott Biddle was a lecturer.
  Fact 2.3: John Scott Biddle established a film-making career.
  Fact 2.4: John Scott Biddle's film-making career spanned more than forty years.

Retrieved items:
<item 1>
John Biddle (Unitarian)
John Biddle or Bidle (born Wotton-under-Edge, Gloucestershire, England, 14 January 1615 – died 22 September 1662) was an influential English nontrinitarian, and
Unitarian.

 He is often called "the Father of English Unitarianism".
</item 1>

<item 2>
Jack Bickham
Jack Miles Bickham (September 2, 1930 – July 25, 1997) was an American author who wrote 75 published novels, of which two were made into movies, "The Apple
Dumpling Gang" and "Baker's Hawk".
</item 2>

<item 3>
Beautiful Darling
Beautiful Darling: The Life and Times of Candy Darling, Andy Warhol Superstar is a 2010 feature-length documentary film about Candy Darling, the transgender
pioneer, actress and Andy Warhol Superstar.

 The film was written and directed by James Rasin and features Chloë Sevigny as "the voice of Candy Darling", reading from Candy's private diaries and letters.

 Patton Oswalt voices Andy Warhol and Truman Capote.

 Louis Durra composed the score.
</item 3>

<item 4>
Alexander Butler
Alexander Butler was a British film director who made over sixty features and short films during the 1910s and 1920s including many for G.B. Samuelson's
production company.

 Butler directed several British films in Hollywood in 1920, where Samuelson had made an arrangement with Universal Pictures.

 Amongst his notable films are the Sherlock Holmes adaptation "The Valley of Fear" (1916) and the early British horror film "The Beetle" (1919).
</item 4>

<item 5>
Harry Sweet
Harry Sweet (October 2, 1901 – June 18, 1933) was an American actor, director and screenwriter.

 He appeared in 57 films between 1919 and 1932.

 He also directed 54 films between 1920 and 1933, including one Harry Langdon short, two of the Tay Garnett- penned comedies Stan Laurel made for Joe Rock, and
fifteen of the earliest entries in the Edgar Kennedy "Average Man" series.
</item 5>

<item 6>
John Biddle (Michigan politician)
John Biddle (March 2, 1792 – August 25, 1859) was a delegate to the United States Congress from the Michigan Territory.
</item 6>

<item 7>
John Dunning (film producer)
John Dunning (April 27, 1927–September 19, 2011) was a pioneering Canadian film producer from Montreal who co-founded the Canadian film production company
Cinépix and produced early works by notable Canadian directors David Cronenberg and Ivan Reitman.

 Dunning launched Cinépix with partner André Link in Montreal in the early 1960s.

 Their biggest commercial success—and the first Canadian box office hit—came with Reitman’s "Meatballs" (1979).
</item 7>

<item 8>
John Biddle (yachting cinematographer)
John Scott Biddle (1925–2008) was a foremost yachting cinematographer and lecturer, establishing a film-making career that spanned more than forty years.

 His films captured not only the technical aspects of sailing but also the human story in events as tranquil as a Nova Scotia cruise and as grand as the
America's Cup Races.
</item 8>

<item 9>
Charles John Biddle
Charles John Biddle (April 30, 1819 – September 28, 1873) was an American soldier, lawyer, congressman, and newspaper editor.
</item 9>

<item 10>
Biddle family
The American Biddle family of Philadelphia began when William Biddle (1630–1712) and Sarah Kempe (1634–1709), Quakers, emigrated from England to America in
1681, in part, to avoid religious persecution.

 Having acquired extensive rights to over 43000 acre of lands in Quaker West Jersey, they settled first at Burlington.

 Two third generation brothers, William Biddle, 3rd (1698–1756), and John Biddle (1707–1789), moved from Mount Hope (1684) near Bordentown to Philadelphia in
the 1720s and 1730s and constituted the first generation of the Philadelphia Biddle family.
</item 10>

<item 11>
John Steiner
John Steiner (born 7 January 1941 in Chester, Cheshire) is an English actor.

 Tall, thin and gaunt, Steiner attended the Royal Academy of Dramatic Arts and worked for a few years at the BBC.

 Steiner featured in a lead role in a television production of "Design for Living" by Noël Coward.

 Later he found further work primarily in films including "Marat/Sade" (1967), and the original "Bedazzled" (1967) with Peter Cook and Dudley Moore.

 In 1969, Steiner was hired to play a part in the spaghetti western "Tepepa", and also appeared opposite Franco Nero in "White Fang", directed by Lucio Fulci.
</item 11>

<item 12>
Charles J. Biddle (aviator)
Major Charles John Biddle (13 May 1890 – 22 March 1972) was an American aviator, attorney, and author.

 He was a flying ace during World War I.

 Postwar, he launched a career in law and wrote his memoirs.
</item 12>

<item 13>
Nina, the Flower Girl
Nina, the Flower Girl is a lost 1917 silent drama film produced by D. W. Griffith through his Fine Arts Films and distributed by Triangle Film Corporation.

 The film starred Bessie Love, an up-and-coming ingenue actress.

 It also marked the final acting role for Elmer Clifton, who was by then moving on to directing full-time.
</item 13>

<item 14>
John Biddle (United States Army general)
John Biddle (February 2, 1859 – January 18, 1936) was career United States Army officer who became superintendent of the United States Military Academy.
</item 14>

<item 15>
Kevin Brownlow
Kevin Brownlow (born 2 June 1938) is a British film historian, television documentary-maker, filmmaker, author, and film editor.

 Brownlow is best known for his work documenting the history of the silent era.

 Brownlow became interested in silent film at the age of eleven.

 This interest grew into a career spent documenting and restoring film.

 He has rescued many silent films and their history.

 His initiative in interviewing many largely forgotten, elderly film pioneers in the 1960s and 1970s preserved a legacy of early mass-entertainment cinema.

 Brownlow received an Academy Honorary Award at the 2nd Annual Governors Awards given by the Academy of Motion Picture Arts and Sciences on 13 November 2010.

 This was the first occasion on which an Academy Honorary Award was given to a film preservationist.
</item 15>

<item 16>
Dennis Fimple
Dennis Clarke Fimple (November 11, 1940 – August 23, 2002) was an American character actor.

 He appeared in a variety of TV shows including "Here Come the Brides", "Petticoat Junction", "Matt Houston", "M*A*S*H", "Centennial", "Simon & Simon", "Sledge
Hammer!

", "Knight Rider", "Quantum Leap" and "ER".

 He also had roles in films such as "Truck Stop Women" (1974), "The Apple Dumpling Gang" (1975), "Mackintosh and T.J." (1975), "Stay Hungry" (1976), "King Kong"
(1976), "The Shadow of Chikara" (1977), "Goin' South" (1978), "The Wild Women of Chastity Gulch" (1982) and "Maverick" (1994), and shared the lead in
"Bootleggers" (1974) and "Creature from Black Lake" (1976).
</item 16>

<item 17>
Lowell Sherman
Lowell J. Sherman (October 11, 1885 – December 28, 1934) was an American actor and film director.

 At a time when it was highly unusual, he was both the actor and director on several films in the early 1930s, before completely transitioning to the role of
director.

 At the height of his career, after scoring huge successes with his direction of the films "She Done Him Wrong" and "Morning Glory" (which starred Mae West and
won her first Academy Award for Katharine Hepburn respectively), he succumbed to pneumonia after a brief illness.
</item 17>

<item 18>
Sam Taylor (director)
Sam Taylor (August 13, 1895, New York City – March 6, 1958, Santa Monica) was a film director, screenwriter, and producer, most active in the silent film era.

 Taylor is best known for his comedic directorial work with Harold Lloyd and Mary Pickford, and also later worked with Laurel and Hardy.
</item 18>

<item 19>
Frankie Darro
Frankie Darro (born Frank Johnson, Jr.

 December 22, 1917 – December 25, 1976) was an American actor and later in his career a stuntman.

 He began his career as a child actor in silent films, progressed to lead roles and co-starring roles in adventure, western, dramatic, and comedy films, and
later became a character actor and voice-over artist.

 He is known for his role as Lampwick, the unlucky boy turned into a donkey in Walt Disney's 2nd animated feature, "Pinocchio", which was originally released in
February 1940.
</item 19>

<item 20>
Millard Webb
Millard Webb (6 December 1893 – 21 April 1935), was an American screenwriter and director.

 He directed 20 films between 1920 and 1933.

 His best-known film is the 1926 silent John Barrymore adventure "The Sea Beast" costarring Dolores Costello.

 Webb also directed the early sound Florenz Ziegfeld produced talkie "Glorifying the American Girl" released by Paramount in 1929.

 His active years were from 1916 to 1933.
</item 20>
=== END ITEM id=539a5e1e9dfe02e6 ===

=== ITEM id=02d8fe361a32367f ===
Gold sentences and facts:
Sentence 0: Brain tissue consumes a large amount of energy in proportion to its volume , so large brains place severe metabolic demands on animals . The need to limit body weight in order , for example , to fly , has apparently led to selection for a reduction of brain size in some species , such as bats . Most of the brain 's energy consumption goes into sustaining the electric charge ( membrane potential ) of neurons . Most vertebrate species devote between 2 % and 8 % of basal metabolism to the brain . In primates , however , the percentage is much higher -- in humans it rises to 20 -- 25 % . The energy consumption of the brain does not vary greatly over time , but active regions of the cerebral cortex consume somewhat more energy than inactive regions ; this forms the basis for the functional brain imaging methods PET , fMRI , and NIRS . The brain typically gets most of its energy from oxygen - dependent metabolism of glucose ( i.e. , blood sugar ) , but ketones provide a major alternative source , together with contributions from medium chain fatty acids ( caprylic and heptanoic acids ) , lactate , acetate , and possibly amino acids .
  Fact 0.0: Brain tissue consumes a large amount of energy in proportion to its volume.
  Fact 0.1: Large brains place severe metabolic demands on animals.
  Fact 0.2: The need to limit body weight, for example in order to fly, has apparently led to selection for a reduction of brain size in some species.
  Fact 0.3: Bats are one of the species that have apparently been selected for reduced brain size.
  Fact 0.4: Most of the brain's energy consumption goes into sustaining the electric charge (membrane potential) of neurons.
  Fact 0.5: Most vertebrate species devote between 2% and 8% of basal metabolism to the brain.
  Fact 0.6: In primates, the percentage of basal metabolism devoted to the brain is much higher.
  Fact 0.7: In humans, the brain's share of basal metabolism rises to 20-25%.
  Fact 0.8: The energy consumption of the brain does not vary greatly over time.
  Fact 0.9: Active regions of the cerebral cortex consume somewhat more energy than inactive regions.
  Fact 0.10: This difference in energy use forms the basis for the functional brain imaging methods PET, fMRI, and NIRS.
  Fact 0.11: The brain typically gets most of its energy from oxygen-dependent metabolism of glucose (blood sugar).
  Fact 0.12: Ketones provide a major alternative energy source for the brain.
  Fact 0.13: Medium chain fatty acids (caprylic and heptanoic acids), lactate, acetate, and possibly amino acids also contribute to the brain's energy supply.

Retrieved items:
<item 1>
Brain
In mammals , the cerebral cortex tends to show large slow delta waves during sleep , faster alpha waves when the animal is awake but inattentive , and chaotic -
looking irregular activity when the animal is actively engaged in a task . During an epileptic seizure , the brain 's inhibitory control mechanisms fail to
function and electrical activity rises to pathological levels , producing EEG traces that show large wave and spike patterns not seen in a healthy brain .
Relating these population - level patterns to the computational functions of individual neurons is a major focus of current research in neurophysiology .
Metabolism All vertebrates have a blood -- brain barrier that allows metabolism inside the brain to operate differently from metabolism in other parts of the
body . Glial cells play a major role in brain metabolism by controlling the chemical composition of the fluid that surrounds neurons , including levels of ions
and nutrients . Brain tissue consumes a large amount of energy in proportion to its volume , so large brains place severe metabolic demands on animals . The
need to limit body weight in order , for example , to fly , has apparently led to selection for a reduction of brain size in some species , such as bats .
</item 1>

<item 2>
Brain
`` Acetate transport and utilization in the rat brain '' . J Neurochem. 109 Suppl 1 ( Suppl 1 ) : 46 -- 54 . doi : 10.1111 / j. 1471 - 4159.2009. 05895. x . PMC
2722917 . PMID 19393008 . Jump up ^ Soengas , JL ; Aldegunde , M ( 2002 ) . `` Energy metabolism of fish brain '' . Comparative Biochemistry and Physiology B.
131 ( 3 ) : 271 -- 296 . doi : 10.1016 / S1096 - 4959 ( 02 ) 00022 - 2 . PMID 11959012 . ^ Jump up to : Carew , TJ ( 2000 ) . `` Ch. 1 '' . Behavioral
Neurobiology : the Cellular Organization of Natural Behavior . Sinauer Associates . ISBN 978 - 0 - 87893 - 092 - 0 . Jump up ^ Dafny , N. `` Anatomy of the
spinal cord '' .
</item 2>

<item 3>
Brain
These studies complemented the anatomical picture with a conception of the brain as a dynamic entity . Reflecting the new understanding , in 1942 Charles
Sherrington visualized the workings of the brain waking from sleep : The great topmost sheet of the mass , that where hardly a light had twinkled or moved ,
becomes now a sparkling field of rhythmic flashing points with trains of traveling sparks hurrying hither and thither . The brain is waking and with it the mind
is returning . It is as if the Milky Way entered upon some cosmic dance . Swiftly the head mass becomes an enchanted loom where millions of flashing shuttles
weave a dissolving pattern , always a meaningful pattern though never an abiding one ; a shifting harmony of subpatterns . -- Sherrington , 1942 , Man on his
Nature The invention of electronic computers in the 1940s , along with the development of mathematical information theory , led to a realization that brains can
potentially be understood as information processing systems . This concept formed the basis of the field of cybernetics , and eventually gave rise to the field
now known as computational neuroscience .
</item 3>

<item 4>
Brain
Hum Brain Mapp. 16 ( 1 ) : 14 -- 23 . doi : 10.1002 / hbm. 10026 . PMID 11870923 . Jump up ^ Ebert , D. ; Haller , RG. ; Walton , ME . ( Jul 2003 ) . `` Energy
contribution of octanoate to intact rat brain metabolism measured by 13C nuclear magnetic resonance spectroscopy '' . J Neurosci. 23 ( 13 ) : 5928 -- 35 . PMID
12843297 . Jump up ^ Marin - Valencia , I. ; Good , LB. ; Ma , Q. ; Malloy , CR. ; Pascual , JM . ( Feb 2013 ) . `` Heptanoate as a neural fuel : energetic and
neurotransmitter precursors in normal and glucose transporter I - deficient ( G1D ) brain '' . J Cereb Blood Flow Metab. 33 ( 2 ) : 175 -- 82 . doi : 10.1038 /
jcbfm. 2012.151 . PMC 3564188 .
</item 4>

<item 5>
The cited studies examine alternative brain fuels using ¹³C magnetic resonance methods: octanoate metabolism in intact rat brain, heptanoate’s energetic and
neurotransmitter-precursor roles in normal and GLUT1-deficient brains, blood lactate’s contribution to human brain energy metabolism, and acetate transport and
utilization in rat brain.
</item 5>

<item 6>
Brain
PMID 7282965 . Jump up ^ Raichle , M ; Gusnard , DA ( 2002 ) . `` Appraising the brain 's energy budget '' . Proc. Natl. Acad. Sci. U.S.A. 99 ( 16 ) : 10237 --
10239 . Bibcode : 2002PNAS ... 9910237R . doi : 10.1073 / pnas. 172399499 . PMC 124895 . PMID 12149485 . Jump up ^ Mehagnoul - Schipper , DJ ; Van Der Kallen ,
BF ; Colier , WNJM ; Van Der Sluijs , MC ; Van Erning , LJ ; Thijssen , HO ; Oeseburg , B ; Hoefnagels , WH ; Jansen , RW ( 2002 ) . `` Simultaneous
measurements of cerebral oxygenation changes during brain activation by near - infrared spectroscopy and functional magnetic resonance imaging in healthy young
and elderly subjects '' . Hum Brain Mapp. 16 ( 1 ) : 14 -- 23 .
</item 6>

<item 7>
The references cover acetate transport and utilization in the rat brain (J Neurochem, 2009), energy metabolism in fish brains (Comparative Biochemistry and
Physiology B, 2002), cellular organization of natural behavior (Carew, 2000), and spinal cord anatomy (Dafny).
</item 7>

<item 8>
The brain centrally controls the body by coordinating muscle activity and hormone secretion, enabling rapid, integrated responses to the environment. Simple
reflexes can occur in the spinal cord or peripheral ganglia, while purposeful behavior based on complex sensory input requires the brain’s
information-integration abilities. Individual brain cells are well understood, but how large neural ensembles cooperate remains unclear. Neuroscience often
models the brain as a biological information-processing system, and this article compares brains across animals, especially vertebrates.
</item 8>

<item 9>
Brain
However , the Human Brain Project is trying to build a realistic , detailed computational model of the entire human brain . The wisdom of this approach has been
publicly contested , with high - profile scientists on both sides of the argument . In the second half of the 20th century , developments in chemistry ,
electron microscopy , genetics , computer science , functional brain imaging , and other fields progressively opened new windows into brain structure and
function . In the United States , the 1990s were officially designated as the `` Decade of the Brain '' to commemorate advances made in brain research , and to
promote funding for such research . In the 21st century , these trends have continued , and several new approaches have come into prominence , including
multielectrode recording , which allows the activity of many brain cells to be recorded all at the same time ; genetic engineering , which allows molecular
components of the brain to be altered experimentally ; genomics , which allows variations in brain structure to be correlated with variations in DNA properties
and neuroimaging . Other uses As food Gulai otak , cattle 's brain curry from Indonesia Animal brains are used as food in numerous cuisines .
</item 9>

<item 10>
Brain
2012.151 . PMC 3564188 . PMID 23072752 . Jump up ^ Boumezbeur , F. ; Petersen , KF. ; Cline , GW. ; Mason , GF. ; Behar , KL. ; Shulman , GI. ; Rothman , DL. (
Oct 2010 ) . `` The contribution of blood lactate to brain energy metabolism in humans measured by dynamic 13C nuclear magnetic resonance spectroscopy '' . J
Neurosci. 30 ( 42 ) : 13983 -- 91 . doi : 10.1523 / JNEUROSCI. 2040 - 10.2010 . PMC 2996729 . PMID 20962220 . Jump up ^ Deelchand , DK. ; Shestov , AA. ; Koski
, DM. ; Uğurbil , K. ; Henry , PG . ( May 2009 ) . `` Acetate transport and utilization in the rat brain '' . J Neurochem.
</item 10>

<item 11>
The references include a Brain article (PMID 7282965), Raichle and Gusnard’s 2002 discussion of the brain’s energy budget in *PNAS* (99:10237–10239; PMID
12149485), and a study by Mehagnoul-Schipper et al. (2002) comparing near-infrared spectroscopy and fMRI measurements of cerebral oxygenation during brain
activation in healthy young and older adults (*Human Brain Mapping* 16:14
</item 11>

<item 12>
Brain
Jump up ^ Armstrong , E ( 1983 ) . `` Relative brain size and metabolism in mammals '' . Science . 220 ( 4603 ) : 1302 -- 1304 . Bibcode : 1983Sci ... 220.1302
A . doi : 10.1126 / science. 6407108 . PMID 6407108 . Jump up ^ Jerison , HJ ( 1973 ) . Evolution of the Brain and Intelligence . Academic Press . pp. 55 -- 74
. ISBN 978 - 0 - 12 - 385250 - 2 . Jump up ^ Parent , A ; Carpenter , MB ( 1995 ) . `` Ch. 1 '' . Carpenter 's Human Neuroanatomy . Williams & Wilkins . ISBN
978 - 0 - 683 - 06752 - 1 . Jump up ^ Pardridge , W ( 2005 ) . `` The Blood - Brain Barrier : Bottleneck in Brain Drug Development '' . NeuroRx. 2 ( 1 ) : 3 --
14 .
</item 12>

<item 13>
The material combines a broad neuroscience bibliography with an overview of brain structure, function, and research. It covers neurons, glia, synapses,
neurotransmitters, energy use, brain rhythms, development, plasticity, memory, motivation, sleep, circadian timing, sensory processing, and movement. It
describes roles of the cortex, hippocampus, basal ganglia, cerebellum, hypothalamus, brainstem, and spinal cord; compares brains across species; and traces
discoveries from classical anatomy through
</item 13>

<item 14>
Brain
Brain - wikipedia Brain Jump to : navigation , search This article is about the brains of all types of animals , including humans . For information specific to
the human brain , see Human brain . For other uses , see Brain ( disambiguation ) and Brains ( disambiguation ) . Not to be confused with Brane . Brain A
chimpanzee brain Identifiers MeSH D001921 NeuroNames 21 TA A14. 1.03. 001 FMA 50801 Anatomical terminology ( edit on Wikidata ) The brain is an organ that
serves as the center of the nervous system in all vertebrate and most invertebrate animals . The brain is located in the head , usually close to the sensory
organs for senses such as vision . The brain is the most complex organ in a vertebrate 's body . In a human , the cerebral cortex contains approximately 15 --
33 billion neurons , each connected by synapses to several thousand other neurons . These neurons communicate with one another by means of long protoplasmic
fibers called axons , which carry trains of signal pulses called action potentials to distant parts of the brain or body targeting specific recipient cells .
</item 14>

<item 15>
Brain
Most of the brain 's energy consumption goes into sustaining the electric charge ( membrane potential ) of neurons . Most vertebrate species devote between 2 %
and 8 % of basal metabolism to the brain . In primates , however , the percentage is much higher -- in humans it rises to 20 -- 25 % . The energy consumption of
the brain does not vary greatly over time , but active regions of the cerebral cortex consume somewhat more energy than inactive regions ; this forms the basis
for the functional brain imaging methods PET , fMRI , and NIRS . The brain typically gets most of its energy from oxygen - dependent metabolism of glucose (
i.e. , blood sugar ) , but ketones provide a major alternative source , together with contributions from medium chain fatty acids ( caprylic and heptanoic acids
) , lactate , acetate , and possibly amino acids . Functions Model of a neural circuit in the cerebellum , as proposed by James S. Albus . Information from the
sense organs is collected in the brain . There it is used to determine what actions the organism is to take . The brain processes the raw data to extract
information about the structure of the environment .
</item 15>

<item 16>
Brain
In rituals Some archaeological evidence suggests that the mourning rituals of European Neanderthals also involved the consumption of the brain . The Fore people
of Papua New Guinea are known to eat human brains . In funerary rituals , those close to the dead would eat the brain of the deceased to create a sense of
immortality . A prion disease called kuru has been traced to this . For Tanning The brain can be useful to hunters : most animals have enough brain matter for
use in the tanning of their own hides . See also Brain -- computer interface Central nervous system disease List of neuroscience databases Neurological disorder
Neuroplasticity Optogenetics Outline of neuroscience References Jump up ^ Pelvig , DP ; Pakkenberg , H ; Stark , AK ; Pakkenberg , B ( 2008 ) . `` Neocortical
glial cell numbers in human brains '' . Neurobiology of Aging. 29 ( 11 ) : 1754 -- 1762 . doi : 10.1016 / j. neurobiolaging. 2007.04. 013 . PMID 17544173 . Jump
up ^ Yuste , Rafael ; Church , George M.
</item 16>

<item 17>
Brain
Norepinephrine , which is involved in arousal , comes exclusively from a nearby small area called the locus coeruleus . Other neurotransmitters such as
acetylcholine and dopamine have multiple sources in the brain , but are not as ubiquitously distributed as glutamate and GABA . Electrical activity Brain
electrical activity recorded from a human patient during an epileptic seizure . As a side effect of the electrochemical processes used by neurons for signaling
, brain tissue generates electric fields when it is active . When large numbers of neurons show synchronized activity , the electric fields that they generate
can be large enough to detect outside the skull , using electroencephalography ( EEG ) or magnetoencephalography ( MEG ) . EEG recordings , along with
recordings made from electrodes implanted inside the brains of animals such as rats , show that the brain of a living animal is constantly active , even during
sleep . Each part of the brain shows a mixture of rhythmic and nonrhythmic activity , which may vary according to behavioral state .
</item 17>

<item 18>
Brain
Physiologically , the function of the brain is to exert centralized control over the other organs of the body . The brain acts on the rest of the body both by
generating patterns of muscle activity and by driving the secretion of chemicals called hormones . This centralized control allows rapid and coordinated
responses to changes in the environment . Some basic types of responsiveness such as reflexes can be mediated by the spinal cord or peripheral ganglia , but
sophisticated purposeful control of behavior based on complex sensory input requires the information integrating capabilities of a centralized brain . The
operations of individual brain cells are now understood in considerable detail but the way they cooperate in ensembles of millions is yet to be solved . Recent
models in modern neuroscience treat the brain as a biological computer , very different in mechanism from an electronic computer , but similar in the sense that
it acquires information from the surrounding world , stores it , and processes it in a variety of ways . This article compares the properties of brains across
the entire range of animal species , with the greatest attention to vertebrates . It deals with the human brain insofar as it shares the properties of other
brains . The ways in which the human brain differs from other brains are covered in the human brain article .
</item 18>

<item 19>
Norepinephrine, involved in arousal, comes from the locus coeruleus; other neurotransmitters have multiple sources. Synchronized neuronal activity produces
measurable EEG/MEG signals. Brain rhythms vary with behavior: delta waves dominate deep sleep, alpha appears during relaxed wakefulness, and active tasks
produce irregular patterns; seizures cause abnormal spikes and waves. Glia regulate brain chemistry, while neural signaling drives high energy use—especially in
humans, where the brain uses 20–25% of basal metabolism
</item 19>

<item 20>
The cited works examine brain size and metabolism in mammals and vertebrates, brain evolution and intelligence, human neuroanatomy, and the blood–brain barrier
as a bottleneck for drug development. They also cover vertebrate central nervous system structure, evidence that larger brains are not always better, and the
relationship between CNS and body metabolism.
</item 20>
=== END ITEM id=02d8fe361a32367f ===
