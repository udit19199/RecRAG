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

=== ITEM id=6eb9bc3e9a6e3426 ===
Gold sentences and facts:
Sentence 0: James Cottriall (born 1 January 1986, Stratford upon Avon) is an English musician, currently living in Los Angeles, California. He became famous throughout Austria with the success of his first single, "Unbreakable", which spent twenty weeks in the Austrian top 40 charts in summer 2010. "Unbreakable" was nominated for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
  Fact 0.0: James Cottriall was born on 1 January 1986 in Stratford upon Avon.
  Fact 0.1: James Cottriall is an English musician.
  Fact 0.2: James Cottriall currently lives in Los Angeles, California.
  Fact 0.3: James Cottriall became famous throughout Austria with the success of his first single, "Unbreakable".
  Fact 0.4: "Unbreakable" spent twenty weeks in the Austrian top 40 charts in summer 2010.
  Fact 0.5: "Unbreakable" was nominated for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
Sentence 1: "Smile" is a song by English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital download on 11 November 2011. It entered the Austrian Singles Chart at number 48, and has peaked to number 12.
  Fact 1.0: "Smile" is a song by English musician James Cottriall.
  Fact 1.1: "Smile" is from James Cottriall's second studio album "Love Is Louder".
  Fact 1.2: "Smile" was released in Austria as a digital download on 11 November 2011.
  Fact 1.3: "Smile" entered the Austrian Singles Chart at number 48.
  Fact 1.4: "Smile" has peaked to number 12.

Retrieved items:
<item 1>
Kirk Reeves
Kirk Reeves (1956–2012), also known as "Working" Kirk Reeves, was an American street musician and entertainer best known for playing a trumpet on the west bank
bridgehead of the Hawthorne Bridge in Portland, Oregon while wearing a Mickey Mouse hat and a white suit.
</item 1>

<item 2>
Maya Pedersen-Bieri
Maya Pedersen-Bieri (born 27 November 1972 in Spiez) is a Swiss-Norwegian skeleton racer who has competed since 1995. She won the gold medal in the women's
skeleton event at the 2006 Winter Olympics in Turin. She retired from the sport in 2010 before returning to compete for Norway (the country of her husband and
coach, Snorre Pedersen) in 2016, becoming at the oldest woman to start a World Cup race when she returned to the top level of skeleton in 2017. She is listed in
the International Bobsleigh and Skeleton Federation athlete registration system as Maya Pedersen.
</item 2>

<item 3>
Big Mouth (TV series)
Nick Kroll as: Nick Birch, an adolescent boy, with a mother named Diane who babies him and father named Elliot who overshares. He also has an older brother
named Judd and a sister named Leah. Maurice the Hormone Monster, a wild thing - type monster who follows Andrew around and is responsible for his brooding
sexual desires, which frequently occur at inappropriate moments. Coach Steve, the middle school gym class teacher, who is incompetent and overly talkative,
often trying to get his colleagues -- or even the students -- to hang out (often to no avail). It is heavily implied that the coach may be mentally disabled.
Kroll also voices Lola, Lady Liberty, a ladybug, Joe Walsh, the ghosts of Picasso and Richard Burton, and Sylvester Stallone.
</item 3>

<item 4>
Peter Ostrum
Peter Gardner Ostrum (/ ˈpiːtər ˈoʊstrəm /; born November 1957) is an American veterinarian and former child actor whose only film role was as Charlie Bucket in
the 1971 motion picture Willy Wonka & the Chocolate Factory.
</item 4>

<item 5>
Dr. Devil and Mr. Hare
Dr. Devil and Mr. Hare is a Warner Bros. "Merrie Melodies" theatrical cartoon short released on March 28, 1964, starring Bugs Bunny and the Tasmanian Devil. It
was directed by Robert McKimson. It was produced by David H. DePatie. The cartoon was animated by Ted Bonnicksen, Warren Batchelder, and George Grandpré. The
cartoon was written by John Dunn.
</item 5>

<item 6>
Hannah Banana
``Hannah Banana ''was written by series regular Cherry Chevapravatdumrong and directed by John Holmquist, before the conclusion of the eighth production season.
Commenting on the original development of the episode, series creator and executive producer Seth MacFarlane stated,`` (The episode) was the result of our
ongoing desire to let the series stagnate, and kind of evolve things that may have run their course. There's only so many times you can do the Evil Monkey
jumping out of that closet, before the joke gets old, and I think often times there's a fear to mess with what works, and change things permanently. (...) We
literally retired the Evil Monkey in this episode, and got a great episode out of it, which was worth it, and kind of evolved the series in a way.'' Singer and
actress Candace Marie provided the voice of Miley Cyrus. Marie received the role when her producer alerted her of the audition, and she eventually received a
call from the Family Guy casting director a month later. Even though the episode mocked Cyrus, Marie did not think she would upset any of Cyrus' fans.
</item 6>

<item 7>
Bob Franceschini
Bob Franceschini (born 1961) is an American jazz saxophonist, songwriter, and arranger. He also plays clarinet and ethnic flutes. He has appeared on more than
eighty albums of other recording artists, including those of Mike Stern, Paul Simon, and Willie Colón. He, Bob Reynolds and Bob Hemenger have hosted two
saxophone retreats in Nashville called the Inside Outside Saxophone Retreat.
</item 7>

<item 8>
Julie Dawn Cole
Julie Dawn Cole (born 26 October 1957) is an English actress who has been active for some 40 years. She began as a child performer in what remains her best -
remembered film, 1971's Willy Wonka & the Chocolate Factory, playing the spoiled Veruca Salt. She has two children.
</item 8>

<item 9>
Happy Birthday to You
None of the early appearances of the ``Happy Birthday to You ''lyrics included credits or copyright notices. The Summy Company registered a copyright in 1935,
crediting authors Preston Ware Orem and Mrs. R. R. Forman. In 1988, Warner / Chappell Music purchased the company owning the copyright for US $25 million, with
the value of`` Happy Birthday'' estimated at US $5 million. Based on the 1935 copyright registration, Warner claimed that the United States copyright will not
expire until 2030, and that unauthorized public performances of the song are illegal unless royalties are paid to Warner. In one specific instance in February
2010, the royalty for a single use was said to be US $700. By one estimate, the song is the highest - earning single song in history, with estimated earnings
since its creation of US $50 million. In the European Union, the copyright for the song expired on January 1, 2017.
</item 9>

<item 10>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 10>

<item 11>
Deep Roy
Deep Roy (born Mohinder Purba; 1 December 1957), sometimes credited as Roy Deep, is a Anglo - Indian actor, stuntman, puppeteer and comedian. Due to his
diminutive size (stated by IMDB to be 4'4 ''or 132 cm), he has appeared in a number of similar - sized roles, such as the Oompa - Loompas in Charlie and the
Chocolate Factory, Keenser in Star Trek and subsequent films (``Kelvin Timeline''), and in television series such as The X-Files, Doctor Who and Eastbound &
Down.
</item 11>

<item 12>
Heureux Anniversaire
Heureux Anniversaire (also known as "Happy Anniversary") is a 1962 French short comedy film directed by Pierre Étaix. It won an Oscar in 1963 for Best Short
Subject.
</item 12>

<item 13>
Deep Roy
Deep Roy (born Mohinder Purba; 1 December 1957), sometimes credited as Roy Deep, is a Kenyan - English actor, stuntman, puppeteer and comedian. Due to his
diminutive size (stated by IMDB to be 4'4 ''or 132 cm), he has appeared in a number of similar - sized roles, such as the Oompa - Loompas in Charlie and the
Chocolate Factory, Keenser in Star Trek and subsequent films (``Kelvin Timeline''), and in television series such as The X-Files, Doctor Who and Eastbound &
Down.
</item 13>

<item 14>
The House of Smiles
The House of Smiles () is a 1991 Italian film directed by Marco Ferreri. It depicts a romance between an old man and an old woman inside a care home.
</item 14>

<item 15>
Happy Birthday to You
None of the early appearances of the ``Happy Birthday to You ''lyrics included credits or copyright notices. The Summy Company registered a copyright in 1935,
crediting authors Preston Ware Orem and Mrs. R. R. Forman. In 1988, Warner / Chappell Music purchased the company owning the copyright for US $25 million, with
the value of`` Happy Birthday'' estimated at US $5 million. Based on the 1935 copyright registration, Warner claimed that the United States copyright will not
expire until 2030, and that unauthorized public performances of the song are illegal unless royalties are paid to Warner. In one specific instance in February
2010, these royalties were said to amount to US $700. By one estimate, the song is the highest - earning single song in history, with estimated earnings since
its creation of US $50 million. In the European Union, the copyright for the song expired on January 1, 2017.
</item 15>

<item 16>
Amy McKenzie
Amy McKenzie (born August 2, 1959 in Appleton, Wisconsin) is an American producer, director, and actress. She is one of the founders of the New Age Vaudeville
theatre company and the Third Avenue Playhouse.
</item 16>

<item 17>
Dave Sharp
Dave Sharp (born 28 January 1959) is an English guitarist who co-founded, along with Mike Peters, the Welsh punk/new wave band The Alarm.
</item 17>

<item 18>
Our Prayer
"Our Prayer" is a wordless hymn composed by Brian Wilson for American rock band the Beach Boys. It was intended for the "Smile" album until the project was
shelved. It was then released on their 1969 album "20/20" with additional production by the Beach Boys without involvement from Wilson. As a solo artist, Wilson
rerecorded and released the piece on his 2004 version of "Smile" in medley with the 1953 doo-wop standard "Gee".
</item 18>

<item 19>
Monsterpiece Theater
While using Muppet characters to act out educational principles, primarily Grover and other Muppet monsters, "Monsterpiece Theater" is also a parody of the
similarly acclaimed PBS show "Masterpiece Theatre", now known simply as "Masterpiece". The theme song is also a modified version of "Fanfare-Rondeau", the
"Masterpiece" theme song, only with trumpets and a much more upbeat tempo.
</item 19>

<item 20>
Don Hassler
Don Hassler (June 6, 1929 – August 20, 2013) was an American composer, musician, and A&R representative. He is known for his membership and performances in jazz
bands and symphonic orchestras, in which he played the saxophone and bassoon. He also served in military bands for seventeen years, including as the commander
of the 63rd Infantry Division Band.
</item 20>

<item 21>
O Sorriso do Lagarto
O Sorriso do Lagarto (The Lizard's Smile) is a Brazilian television series that first aired on Rede Globo in 1991.
</item 21>

<item 22>
Dian Bachar
Dian Bachar (; born October 26, 1970 in Denver, Colorado) is an American actor most notable for his roles in various films by or starring his friends Trey
Parker and Matt Stone, such as "Cannibal! The Musical" (George Noon), "Orgazmo" (Ben Chapleski) and his most famous role as Kenny "Squeak" Scolari in 1998's
"BASEketball", as well as making the occasional appearance on "South Park". He appeared as an alien engineer in "Galaxy Quest". Although the bulk of his scenes
were cut, he can be seen on the DVD's "Special Features".
</item 22>

<item 23>
Pack Up Your Troubles in Your Old Kit-Bag
``Pack Up Your Troubles in Your Old Kit - Bag, and Smile, Smile, Smile ''is the full name of a World War I marching song, published in 1915 in London. It was
written by Welsh songwriter George Henry Powell under the pseudonym of`` George Asaf'', and set to music by his brother Felix Powell.
</item 23>

<item 24>
Ton Masseurs
Ton Masseurs (born 7 December 1947, in Kaatsheuvel, the Netherlands) is a Dutch guitarist noted as one of the first pedal steel guitar players in Europe. He was
the lead guitar/steel guitar player, and a founding member, of the Dutch Country and Western band The Tumbleweeds, who had a number one hit with their version
of the Merle Haggard song "Somewhere Between" (1975). Masseurs was the band's musical leader and producer.
</item 24>

<item 25>
Take Your Daughter to Work Day (The Office)
Michael Scott (Steve Carell) is frustrated that Take Your Daughter to Work Day will force him to tone down his office antics. Toby Flenderson (Paul Lieberstein)
and Stanley Hudson (Leslie David Baker) bring their daughters, Sasha (Delaney Ruth Farrell) and Melissa (Jazz Raycole) respectively, Kevin Malone (Brian
Baumgartner) brings his fiancée's daughter, Abby, and Meredith Palmer (Kate Flannery) brings her son, Jake (Spencer Daniels). Pam Beesly (Jenna Fischer) is
determined to befriend one child by the end of the day. She tries with Abby, who instead takes a liking to Jim. Pam watches, clearly endeared to Jim's way with
kids. Sasha walks into Michael's office and plays with his toys, and after his jokes she is quite fond of him. Melissa develops a crush on Ryan Howard (B.J.
Novak) and asks for his number, while Kelly Kapoor (Mindy Kaling) alerts Stanley that Ryan may be up to something.
</item 25>

<item 26>
Michael T. Scott
Michael T. Scott is an American comedy writer, animation director and creator of the Happy Fatties online cartoon series, which has been featured on several
notable web video sites including, YouTube, Dailymotion, Yahoo! Video, Openfilm, Animation World Network, Crackle, Aniboom, Funny or Die and Newgrounds.
</item 26>

<item 27>
Jason Paige
Jason Paige (born January 6, 1969) is an American singer, writer, record producer, stage, film, and television actor. Paige is best known for singing the first
theme song for the English version of the Pokémon television series.
</item 27>

<item 28>
List of oldest surviving professional wrestlers
6 Mitsuo Momota 7004252230000000000 ♠ 69 years, 21 days September 21, 1948 Most recent match took place at the Wrestle - 1 card on May 14, 2017, in Japan. 7
Yoshiaki Fujiwara 7004250050000000000 ♠ 68 years, 168 days April 27, 1949 Makes occasional appearances in Japan as of 2017. 8 Kevin Sullivan 7004248230000000000
♠ 67 years, 351 days October 26, 1949 Most recent match took place on June 9, 2017 at H2O Wrestling in Williamstown, New Jersey. 9 Jerry Lawler
7004247890000000000 ♠ 67 years, 317 days November 29, 1949 Wrestles in independent shows and is currently a color commentator for WWE. 10 Gran Hamada
7004244260000000000 ♠ 66 years, 319 days November 27, 1950 Makes occasional appearances in Japan as of 2017.
</item 28>

<item 29>
Jamie Gold
Jamie M. Gold (born August 25, 1969) is an American television producer, a talent agent, and poker player, based in Malibu, California. He is known for winning
the 2006 World Series of Poker (WSOP) Main Event and currently divides his time between his activities as president of production for the entertainment company,
Buzznation and poker competition, primarily major tournaments. His 2006 WSOP victory is the fourth largest single payout in poker tournament history.
</item 29>

<item 30>
Royal Parker
Royal Pollokoff (April 8, 1929 – January 8, 2016), better known by the stage name Royal Parker, was an American television personality. In a broadcasting career
spanning the 1940s–1990s, he appeared in various roles, becoming a staple on television screens in the Baltimore, Maryland, area.
</item 30>

<item 31>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 31>

<item 32>
Mandel Karlsson
Mandel Karlsson, also known as 91:an Karlsson or simply 91:an, is a Swedish comic book character and the main protagonist in the comic strip series "" (Eng: "№
91"). He was created in 1932 by Rudolf Petersson. The series is now published in its own bi-weekly comic book, "", and also as a single strip in the popular
weekly women's magazine "Året Runt".
</item 32>

<item 33>
Snooper and Blabber
Snooper and Blabber is one of the sequences from "The Quick Draw McGraw Show". This show was produced by Hanna-Barbera between 1959 and 1962.
</item 33>

<item 34>
He Comes Up Smiling
He Comes Up Smiling is a 1918 American comedy film produced by and starring Douglas Fairbanks and directed by Allan Dwan.
</item 34>

<item 35>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 35>

<item 36>
Barry Manilow discography
Barry Manilow is an American singer–songwriter, musician, arranger, producer, and conductor. His discography consists of 31 studio albums, 6 live albums, 17
compilation albums, and 57 singles. His first album, "Barry Manilow", was released in 1973. He is best known for such recordings as "Mandy", "Can't Smile
Without You", and "Copacabana (At the Copa)". To date, he has sold more than 80 million records worldwide, making him one of the best selling recording artists
of all time.
</item 36>

<item 37>
Trollkins
Trollkins is a 1981 animated series produced by Hanna-Barbera Productions that aired for one season on CBS. The show was inspired from "The Dukes of Hazzard"
and "The Smurfs". Essentially a cross between "The Smurfs" (which incidentally premiered the same day, September 12, 1981, in the same time slot at 8:30 ET) and
"The Dukes of Hazzard", it followed the (mis)adventures of Blitz, Pixlee, and Flooky.
</item 37>

<item 38>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is best known for voicing the role of Lois Griffin on
the animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 38>

<item 39>
Emmett Williams
Emmett Williams (4 April 1925 – 14 February 2007) was an American poet and visual artist. He was married to British visual artist Ann Nöel.
</item 39>

<item 40>
Kimeru
Kimeru (most often written either in Romaji (Kimeru) or with Katakana (キメル), but has been written as きめる (Hiragana) and (決める) (Kanji), born June 17, 1980) is a
Japanese pop musician, singer, and stage actor. He is most famous for his work with "The Prince of Tennis". He adopted the stage name Kimeru, which means ""to
decide"" in Japanese, before debuting. Kimeru's birth name has never been announced publicly.
</item 40>

<item 41>
The Two Sides of the Smothers Brothers
The Two Sides of the Smothers Brothers (released September 1, 1962 on Mercury Records) is the second comedy album by the Smothers Brothers. Side A (tracks 1-6)
consisted of comedy and was recorded at The Crystal Palace in St. Louis during a live performance. Side B (tracks 7-12) was recorded at the Bell Sound Studio in
New York City with a full orchestra and represented the singing side of the boys. It reached number 26 on the "Billboard" Pop Albums chart.
</item 41>

<item 42>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 42>

<item 43>
A Piñata Named Desire
"A Piñata Named Desire" is the eleventh episode of the sixth season of the animated comedy series "American Dad!". It first aired on Fox in the United States on
February 13, 2011. This episode mainly centers on Roger and Stan, who begin to experience tensions growing against each other for the dominant figure in the
house. Roger becomes tired of Stan's stance as the authoritarian figure of the house, and he challenges Stan's leadership qualities. Stan insists that he is
better at Roger at everything, and he tells him that he has a mission that involves acting. Unknown to Stan, Roger spies on him, only to find out that Stan is a
terrible actor. Roger later boasts to the house that he is a better actor than Stan, but he eventually teaches him to improve his acting skills. Meanwhile,
Steve and his friends plan to throw their last slumber party together.
</item 43>

<item 44>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is known for voicing the role of Lois Griffin on the
animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 44>

<item 45>
Trigger Happy!
Trigger Happy! is the sole album led by American jazz double bassist Trigger Alpert which was recorded in 1956 for the Riverside label. The album was also
issued under Zoot Sims Al Cohn and Tony Scott's names as East Coast Sounds.
</item 45>

<item 46>
Bill Fagerbakke
William Mark Fagerbakke (/ ˈfeɪɡərbɑːki /; born October 4, 1957) is an American actor and voice actor. He is best known for his long - running roles as Patrick
Star in the animated series SpongeBob SquarePants and Michael ``Dauber ''Dybinski on the sitcom Coach. He also appeared in 12 episodes of the sitcom How I Met
Your Mother as Marshall Eriksen's father Marvin.
</item 46>

<item 47>
Celesta
The celesta has been common in cinema for decades. In addition to supplementing numerous soundtrack orchestrations for films of the 1930s, 1940s and 1950s, the
celesta has occasionally been spotlighted to invoke a whimsical air. For example, in Pinocchio (1940), a small motif on the celesta is used whenever the Blue
Fairy appears out of thin air or performs magic. Celesta also provides the signature opening of Pure Imagination, a song (sung by Gene Wilder) from the 1971
film Willy Wonka & the Chocolate Factory. Composer John Williams's scores for the first three Harry Potter films feature the instrument, particularly in the
first two films' frequent statements of ``Hedwig's Theme ''.
</item 47>

<item 48>
Just to See You Smile
``Just to See You Smile ''is a song written by Mark Nesler and Tony Martin, and performed by American country music artist Tim McGraw. It was released in August
1997 as the third single from McGraw's fourth studio album Everywhere. Having spent 42 weeks on the Billboard chart, it set what was then a record for being the
longest - running single on the Billboard country chart since the inception of Nielsen SoundScan in 1990. It was also the longest chart run for any country
single in the 1990s.
</item 48>

<item 49>
Del LaGrace Volcano
Del LaGrace Volcano (born July 26th, 1957) is a genderqueer artist, performer, and activist from California. A formally trained photographer, Del's work
includes installation, performance and film and interrogates the performance of gender on several levels, especially the performance of masculinity and
femininity.
</item 49>

<item 50>
Saturday Night Live (season 5)
To keep the show going, Lorne Michaels upgraded many of the show's writers to featured cast member status: Peter Aykroyd (Dan's brother), Jim Downey, Brian
Doyle-Murray (Bill's brother), Don Novello, Tom Schiller and Alan Zweibel. Band leader Paul Shaffer also joined the cast, becoming the first person from the
"SNL" band to become a cast member. Harry Shearer joined the show as a featured cast member and was promoted to repertory status during the season.
</item 50>

<item 51>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 51>

<item 52>
Lucy Fallon
Lucy Fallon Lucy Elizabeth Fallon (1995 - 11 - 13) 13 November 1995 (age 22) Blackpool, Lancashire, England Occupation Actress Years active 2015 -- present
Known for Coronation Street (2015 --) Home town Cleveleys, Lancashire, England
</item 52>

<item 53>
Paul Bühlmann
Paul Bühlmann (12 February 1927 – 15 July 2000) was a Swiss comedian, radio personality, and stage and film actor starring usually in Swiss German language
cinema and television and stage productions.
</item 53>

<item 54>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 54>

<item 55>
Jim Halpert
His character serves as the intelligent, mild - mannered straight man role to Michael, although it is also defined by a rivalrous pranking on fellow salesman
Dwight Schrute and a romantic interest in receptionist Pam Beesly, whom he begins dating in the fourth season, marries in the sixth, and has children with in
the sixth and eighth.
</item 55>

<item 56>
Hello Tomorrow (album)
Hello Tomorrow is the ninth studio album by saxophone player Dave Koz. It was his first album released by Concord Records on October 19, 2010. Koz himself
provided vocals on "This Guy's in Love with You". The album peaked at number 1 on Billboard Jazz Albums chart. on November 30, 2011, the album received a
Nomination in 54th Grammy Awards for Best Pop Instrumental Album.
</item 56>

<item 57>
Giovanni Cifolelli
Giovanni Cifolelli was an Italian mandolin virtuoso and dramatic composer whose date and place of birth are unknown. In 1764 he made his appearance in Paris as
a mandolin virtuoso and was highly esteemed, both as a performer and teacher. He published his "Method for the mandolin" while residing in Paris, which met with
great success throughout France, being the most popular of its period.
</item 57>

<item 58>
Metal Mickey
The character of Metal Mickey first appeared on British television in the ITV children's magazine show "The Saturday Banana," produced by Southern Television in
1978. Humphrey Barclay saw Mickey on Jimmy Savile's 'Jim'll Fix It' television show. Seeing the children chatting in the marketplace with the friendly robot,
this led to the creation of the "Metal Mickey" television show. Within a month the pilot had been video-taped and shortly after this the series went live with
its first six episodes. 41 episodes were made in total, broadcast over three separate seasons between September 1980 and January 1983. The show attracted
viewing figures of around 12 million at its peak. Micky Dolenz, formerly of The Monkees pop group, was brought in to produce and direct the series along with
Nic Phillips and David Crossman.
</item 58>

<item 59>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 59>

<item 60>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 60>

<item 61>
Arnaud Joyet
Arnaud Joyet (born 3 April 1974) is a French singer, musician, comedian and theatre director. He plays Stan in the series "Hero Corp".
</item 61>

<item 62>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 62>

<item 63>
Bob Ross
Robert Norman Ross (October 29, 1942 -- July 4, 1995) was an American painter, art instructor, and television host. He was the creator and host of The Joy of
Painting, an instructional television program that aired from 1983 to 1994 on PBS in the United States, and also aired in Canada, Latin America, and Europe.
Ross went from being a public television personality in the 1980s and 1990s to being an Internet celebrity in the 21st century, becoming popular with fans on
YouTube and many other websites after his death.
</item 63>

<item 64>
Smile (James Cottriall song)
"Smile" is a song by English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital download on 11
November 2011. It entered the Austrian Singles Chart at number 48, and has peaked to number 12.
</item 64>

<item 65>
Melissa Reeves
Melissa Reeves Reeves (left) with Ty Treadway in 2010 Melissa Brennan (1967 - 03 - 14) March 14, 1967 (age 50) Eatontown, New Jersey, U.S. Other names Melissa
Brennan Missy Brennan Melissa B. Reeves Melissa Brennan Reeves Missy Reeves Occupation Actress Years active 1983 -- present Spouse (s) Scott Reeves (m. 1990)
Children
</item 65>

<item 66>
Please Smile Again
"Please Smile Again" is Namie Amuro's 17th solo single on the Avex Trax label. Although the single "Think of Me / No More Tears" (2001) was slated to be
released in December, it was pushed back until the next year making "Please Smile Again" the last single to precede her 4th studio album, "Break the Rules"
(2000). It was certified gold for 200,000 copies shipped to stores.
</item 66>

<item 67>
John Viener
John D. Viener (born July 10, 1972) is an American actor, voice actor, writer, and comedian. Viener was born in New York City, New York. He is a writer and
producer on the television series "Family Guy", where he also voices many miscellaneous characters.
</item 67>

<item 68>
Derek Drymon
Derek Drymon (born November 19, 1968) is an American writer, storyboard artist, television director, executive producer, and supervising producer. He has worked
on numerous animated cartoon productions of the 1990s and 2000s, best known for his work on "Rocko's Modern Life", "SpongeBob SquarePants" and "Adventure Time".
</item 68>

<item 69>
Demi's Birthday Suit
Demi's Birthday Suit, or The Suit, was a trompe-l'œil body painting by Joanne Gair photographed by Annie Leibovitz that was featured on the cover of the "Vanity
Fair" August 1992 issue to commemorate and exploit the success of Leibovitz's "More Demi Moore" cover photo of Demi Moore one year earlier. As an example of
modern body painting artwork, it raised the profile of Gair in pop culture as an artist in that genre.
</item 69>

<item 70>
Roger Carel
Roger Carel (born Roger Bancharel; 14 August 1927) is a French actor and voice talent, known for his recurring film roles as Asterix, the French voice of "Star
Wars'" C-3PO, and the French voice of Winnie-the-Pooh, Piglet, and Rabbit in Winnie the Pooh. He is also dubbing David Suchet as Hercule Poirot in Agatha
Christie's Poirot. He also voiced Wally Gator, Mickey Mouse, Yogi Bear, Kermit the Frog, Heathcliff, Foghorn Leghorn, ALF and many other famous characters in
French. He was born in Paris, France.
</item 70>

<item 71>
Yo Yo Honey Singh
Hirdesh Singh (born 15 March 1983), better known by his stage name Yo Yo Honey Singh or Honey Singh, is an Indian music producer, Indi - pop singer and film
actor. He started as a session and recording artist, and became a Bhangra music producer. He has also begun to produce music for Bollywood films.
</item 71>

<item 72>
Joel Chasnoff
Joel Chasnoff (born December 15, 1973) is an American stand-up comedian and writer with stage and screen credits in eight countries, and author of the comic
memoir "The 188th Crybaby Brigade", about his year as a tank soldier in the Israeli Army.
</item 72>

<item 73>
Ricky Wilde
Ricky Wilde (born Richard James Reginald Steven Smith, 6 November 1961, sometimes credited as Ricki Wilde) is a British songwriter, musician, record producer
and brother of singer Kim Wilde, and son of the singer and actor, Marty Wilde.
</item 73>

<item 74>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 74>

<item 75>
Shut Up and Dance (Walk the Moon song)
The music video, a 1980s club - themed movie - style music video, was released on YouTube on October 23, 2014. It stars professional dancer Lauren Taft
alongside Petricca.
</item 75>

<item 76>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 76>

<item 77>
Happy Days (TV theme)
The song was first recorded in 1974 by Jim Haas with a group of other session singers for the first two seasons. These versions of the song were used only
during the closing credits of Seasons 1 and 2, with an updated version of ``Rock Around the Clock ''by Bill Haley and His Comets used as the opening theme. The
song was re-recorded in 1975 with different lyrics for both the opening and closing credits for Seasons 3 through 10. Pratt & McClain released the song as a
single in 1976 from their album Pratt & McClain Featuring Happy Days. Bobby Arvon recorded an updated version of the song in 1983 for the opening and closing
credits of Season 11, with the same lyrics as the version used for seasons 3 - 10.
</item 77>

<item 78>
Jason Mewes
Jason Edward Mewes (born June 12, 1974) is an American television and film actor, film producer and internet radio show host. He has played Jay, the vocal half
of the duo Jay and Silent Bob, in longtime friend Kevin Smith's films.
</item 78>

<item 79>
On the Good Ship Lollipop
``On the Good Ship Lollipop ''was the signature song of child actress Shirley Temple. Temple first sang it in the 1934 movie Bright Eyes. The song was composed
by Richard A. Whiting and the lyrics were supplied by Sidney Clare.
</item 79>

<item 80>
She'll Leave You with a Smile
"She'll Leave You with a Smile" is a song written by Odie Blackmon and Jay Knowles, and recorded by American country music artist George Strait. It was released
in September 2002 as the third and last single from his album "The Road Less Traveled". It was his 38th Number One hit on the "Billboard" Hot Country Singles &
Tracks (now Hot Country Songs) charts. It became his 50th number 1 single (on combined charts) in December 2002. It was also a hit on the Hot 100, peaking at
number 23 and becoming Strait's most successful crossover single to date.
</item 80>

<item 81>
Barbara Pittman
Barbara Pittman (April 6, 1938 – October 29, 2005) was an American singer, one of the few female singers to record at Sun Studio. As a young teenager, she
recorded some demos of songs for others. Pittman's most popular recordings include "I Need A Man" on the Sun label and "Two Young Fools In Love", released on
Sam Phillips' International label.
</item 81>

<item 82>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 82>

<item 83>
Danny Jacobs (actor)
``Afro Circus / I Like to Move It, ''performing as King Julien XIII's singing voice, along with Marty (Chris Rock) (2012)
</item 83>

<item 84>
4 Clowns
4 Clowns is a 1970 documentary compilation film written and directed by Robert Youngson that studies the golden age of comedy through a compilation of rare
silent film footage of the works of Stan Laurel, Oliver Hardy, Charley Chase and Buster Keaton. It was the last feature film project of producer, director, and
writer Robert Youngson.
</item 84>

<item 85>
Jay Johnston
Jay Johnston (born October 22, 1968) is an American actor and comedian best known for his work as a writer and cast member on the HBO sketch comedy series "Mr.
Show" and for playing the role of Officer Jay McPherson on "The Sarah Silverman Program".
</item 85>

<item 86>
Carol Semple
Semple was born in Sewickley, Pennsylvania. She is from a prominent golfing family; her father served as president of the United States Golf Association (USGA)
in 1974 and 1975. Her mother played competitive golf and served on various USGA committees for many years. At age 16, Carol Semple won her first tournament by
defeating her mother in the finals of the Western Pennsylvania Women's Championship.
</item 86>

<item 87>
Snapper Foster
Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless. An original character since the show's inception, the role was
played by William Gray Espy from March 26, 1973 to July 1975, and David Hasselhoff from 1975 to May 1982. Espy briefly reprised the character from February 28,
2003 to March 5, 2003, and Hasselhoff briefly reprised the role from June 15 -- 21, 2010.
</item 87>

<item 88>
Marvin Felix Camillo
Marvin Felix Camillo (born 1937, Newark, New Jersey – January 22, 1988, La Rochelle, France) was an American theater director and actor, noted for his founding
of The Family theater company, a group in New York largely made up of ex-convicts.
</item 88>

<item 89>
The Stars and Stripes Forever
In his autobiography, Marching Along, Sousa wrote that he composed the march on Christmas Day, 1896. He was on an ocean liner on his way home from a vacation
with his wife in Europe and had just learned of the recent death of David Blakely, the manager of the Sousa Band. He composed the march in his head and
committed the notes to paper on arrival in the United States. It was first performed at Willow Grove Park, just outside Philadelphia, on May 14, 1897, and was
immediately greeted with enthusiasm. Following an Act of Congress in 1987, it was officially adopted as the national march of the United States of America.
</item 89>

<item 90>
Lion
The lion dance is a traditional dance in Chinese culture in which performers in lion costumes mimic a lion's movements, often with musical accompaniment from
cymbals, drums and gongs. They are performed at Chinese New Year, the August Moon Festival and other celebratory occasions for good luck.
</item 90>

<item 91>
List of oldest surviving professional wrestlers
Rank Name Sex Age Birth Notes Dory Funk Jr. 7004280100000000000 ♠ 76 years, 251 days February 3, 1941 Still wrestles in his own promotion Funking Conservatory
and various independent promotions in Japan. Great Kojika 7004275610000000000 ♠ 75 years, 167 days April 28, 1942 Still wrestles for Big Japan Pro Wrestling.
Bushwhacker Luke 7004258450000000000 ♠ 70 years, 277 days January 8, 1947 Wrestles independent shows as of 2017 Nikolai Volkoff 7004255660000000000 ♠ 69 years,
363 days October 14, 1947 Wrestled independent shows in the US and Canada as of June 2017. 5 Great Kabuki 7004252360000000000 ♠ 69 years, 34 days September 8,
1948 Most recent match took place on May 21, 2017, in Japan for All Japan Pro Wrestling.
</item 91>

<item 92>
Face of a Fighter
Face of a Fighter is an album by country singer Willie Nelson. It was recorded in 1961 but released in 1978 when Nelson founded his own label company, Lone Star
Records.
</item 92>

<item 93>
Michael Lambert (snowboarder)
Michael Lambert (born June 25, 1986) is a Canadian snowboarder who currently resides in Toronto, Ontario. Michael competes in the Alpine disciplines, Parallel
GS and Parallel Slalom. Lambert has been on the Canadian National Team since 2002 and is currently working with coaches Mark Fawcett and Sylvain Jean. He is
also the Slap cup champion of Stoney island
</item 93>

<item 94>
Peter Ostrum
Peter Gardner Ostrum (/ ˈoʊstrəm /; born November 1957) is an American veterinarian and former child actor whose only film role was as Charlie Bucket in the
1971 motion picture Willy Wonka & the Chocolate Factory.
</item 94>

<item 95>
Annie Esmond
Esmond was born in Surrey, England. She made her stage debut in pantomime in Sheffield in 1891 and later appeared on the American as well as British stage for
many years before going into silent films and later talkies. She became a prolific supporting actress in films, often playing servants and nannies, as in "Dear
Octopus" (1943).
</item 95>

<item 96>
Welcome to Pooh Corner
Welcome to Pooh Corner is a live-action/puppet television series that aired on Disney Channel, featuring the characters from the Winnie the Pooh universe
portrayed by actors in human-sized puppet suits, except Roo, who was originally a traditional puppet. The animatronic costumes used for the characters were
created by Alchemy II, Inc., headed by Ken Forsse who later created Teddy Ruxpin. The show was first aired on April 18, 1983, the day The Disney Channel was
launched. Its timeslot for its early run was at 8:30 a.m. Eastern/Pacific Time, making it the third program of The Disney Channel's 16 (later 18) hour
programming day. Reruns of the show aired on The Disney Channel until at least January 1997.
</item 96>

<item 97>
Kiwil
Kiwil began his career as a stand-up comedian and film actor in Indonesia. He has since appeared in the films "Tulalit", "Paku Kuntilanak", "Setan Budeg", and
"Nenek Gayung". Kiwil also become one of the cast of the Indonesian comedy show "Yuk Keep Smile".
</item 97>

<item 98>
Joseph Seigenthaler
Joseph Seigenthaler (born 1959) is an American sculptor and video artist who was born in Nashville, Tennessee. He earned a BFA in painting from the Memphis
College of Art in 1981. Shortly after graduating, he freelanced sculpting life-sized wax figures for wax museums, primarily the Music Valley Wax Museum in
Nashville and the Country Music Wax Museum in Tamworth, Australia. He studied ceramic art at the Appalachian Center for Craft in Smithville, Tennessee between
1984 and 1986. In 1990, he received an MFA from Northern Illinois University.
</item 98>

<item 99>
Neil Patrick Harris
Neil Patrick Harris (born June 15, 1973) is an American actor, comedian, magician, and singer, known primarily for his comedy roles on television and his
dramatic and musical stage roles. On television, he is known for playing the title character on Doogie Howser, M.D. (1989 -- 1993), Barney Stinson on How I Met
Your Mother (2005 -- 2014, for which he was nominated for four Emmy Awards), and Count Olaf on A Series of Unfortunate Events (2017 onward).
</item 99>

<item 100>
Mickey Mouse
Mickey Mouse First appearance Steamboat Willie November 18, 1928 Created by Walt Disney Ub Iwerks Voiced by Walt Disney (1928 -- 1966) Carl W. Stalling (1929)
Clarence Nash (1934) Jimmy MacDonald (1947 -- 1977) Wayne Allwine (1977 -- 2009) Les Perkins (1986 -- 1987) Bret Iwan (2009 -- present) Chris Diamantopoulos
(2013 -- present) (see voice actors) Developed by Floyd Gottfredson Les Clark Fred Moore Information Full name Michael Mouse Aliases Bob Cratchit King Mickey
Mickey (Wizards of Mickey) Species Mouse Gender Male Occupation Detective (MM Mickey Mouse Mystery Magazine) Family Mickey Mouse family Significant other (s)
Minnie Mouse Pet dog Pluto
</item 100>
=== END ITEM id=6eb9bc3e9a6e3426 ===

=== ITEM id=73593046446c57e4 ===
Gold sentences and facts:
Sentence 0: Cedar Springs is an unincorporated community in west Falls County, Texas, United States. It is located on Farm-to-market road #2027.
  Fact 0.0: Cedar Springs is an unincorporated community in west Falls County, Texas, United States.
  Fact 0.1: Cedar Springs is located on Farm-to-market road #2027.
Sentence 1: Located in Bell County, the district extends into a small portion of Falls County. In addition to Troy, the district also serves the unincorporated communities of Pendleton, Belfalls, and Oenaville.
  Fact 1.0: The district is located in Bell County.
  Fact 1.1: The district extends into a small portion of Falls County.
  Fact 1.2: In addition to Troy, the district also serves Pendleton.
  Fact 1.3: In addition to Troy, the district also serves Belfalls.
  Fact 1.4: In addition to Troy, the district also serves Oenaville.
  Fact 1.5: Pendleton, Belfalls, and Oenaville are unincorporated communities.

Retrieved items:
<item 1>
Birchwood Mall
Birchwood Mall is an enclosed shopping mall located in Fort Gratiot Township, outside the city of Port Huron, Michigan, United States. It is owned and managed
by Brookfield Properties Retail Group, the second-largest mall owner in the United States. The Mall features more than 100 stores, a ten-screen movie theater
run by AMC Theatres, and a food court. JCPenney and Target are the mall's anchor stores, with three vacant anchors last occupied by Carson's, Macy's, and Sears.
The mall is located on 24th Avenue (M-25), north of Interstate 69 (I-69) and I-94.
</item 1>

<item 2>
Clear Springs, Texas
Clear Springs is a historic settlement in Guadalupe County, Texas, United States. It is part of the San Antonio Metropolitan Statistical Area. It shares its
name with the nearby Clear Springs Air Force Base.
</item 2>

<item 3>
Black Lake (Michigan)
Black Lake is located in Cheboygan and Presque Isle counties in northern Michigan, United States. With a surface area of , it is the seventh largest inland lake
in Michigan. The largest body of water in the Black River watershed, it drains through the Lower Black and Cheboygan rivers into Lake Huron. Black Lake is a
summer destination for many families from the suburban Detroit area and from other nearby states as well as residents of the neighboring town of Onaway.
</item 3>

<item 4>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 4>

<item 5>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 5>

<item 6>
Rochester Community Schools (Michigan)
Rochester Community Schools District serves Rochester, the majority of both Oakland Township, and Rochester Hills, as well as parts of Orion Township and Auburn
Hills in northeast Oakland County and parts of Shelby Township and Washington Township in northwest Macomb County, in the U.S. state of Michigan. It currently
has upwards of 14,500 students in 21 buildings, all located in Rochester Hills and Oakland Township, Michigan. The Administration Center is located in the city
of Rochester.
</item 6>

<item 7>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 7>

<item 8>
Cedar Springs, Texas
Cedar Springs is an unincorporated community in west Falls County, Texas, United States. It is located on Farm-to-market road #2027.
</item 8>

<item 9>
Stevensville, Michigan
Stevensville is a village in Berrien County in the U.S. state of Michigan. The village lies within Lincoln Township. The population was 1,142 at the 2010
census.
</item 9>

<item 10>
Claridon, Marion County, Ohio
Claridon is an unincorporated community in Marion County, Ohio, United States. Claridon is located on Ohio State Route 95, east of Marion, between Marion and
Mt. Gilead. The community is served by River Valley Local School District.
</item 10>
=== END ITEM id=73593046446c57e4 ===
