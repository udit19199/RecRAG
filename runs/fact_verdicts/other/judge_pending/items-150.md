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

This file has 4 items.

=== ITEM id=578a95e0aef64854 ===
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
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 1>

<item 2>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 2>

<item 3>
Terry Glaze
Terrence Lee Glaze (born November 29, 1964, Columbus), known as Terry Lee, is a Texas-raised singer and guitarist who is most known for his work in American
heavy metal bands Lord Tracy and Pantera.
</item 3>

<item 4>
Wishing You Were Here
"Wishing You Were Here" is a song written by Peter Cetera for the group Chicago and recorded for their album "Chicago VII" (1974), with lead vocals by Terry
Kath (uncredited on the original album package), while Cetera sang the song's bridge.

 The third single released from that album, it reached #11 on the U.S. "Billboard" Hot 100, #9 on the "Cash Box" Top 100, and hit #1 on the Easy Listening
chart.
</item 4>

<item 5>
Carlos Santana
Carlos Santana    (born July 20, 1947) is a Mexican and American musician who first became famous in the late 1960s and early 1970s with his band, Santana,
which pioneered a fusion of rock and Latin American music.

 The band's sound featured his melodic, blues-based guitar lines set against Latin and African rhythms featuring percussion instruments such as timbales and
congas not generally heard in rock music.

 Santana continued to work in these forms over the following decades.

 He experienced a resurgence of popularity and critical acclaim in the late 1990s.

 In 2003 "Rolling Stone" magazine listed Santana at number 20 on their list of the 100 Greatest Guitarists of All Time.

 He has won 10 Grammy Awards and three Latin Grammy Awards.
</item 5>

<item 6>
Terry Kath
Terry Alan Kath (January 31, 1946 – January 23, 1978) was an American musician and songwriter, best known as the original guitarist, one of the lead singers and
founding members of the rock band Chicago.

 He has been praised by the band for his guitar skills and Ray Charles-influenced vocal style.
</item 6>

<item 7>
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
</item 7>

<item 8>
Lukas Rossi
Lukas Rossi (born December 21, 1976) is a Canadian rock musician and was the winner of the CBS Television reality series "" - a televised audition contest to
become lead singer of the hard rock supergroup "Rock Star Supernova".
</item 8>

<item 9>
The Halo Method
The Halo Method Is an American rock supergroup, formed in 2012 in Hollywood, California.

 It consisted of guitarist Ben Moody (We Are the Fallen, ex-Evanescence), drummer Miles McPherson, vocalist Lukas Rossi (ex-Rock Star Supernova, ex-Daylight
Division) and bassist Josh Newell (ex-In This Moment).
</item 9>

<item 10>
Headspin (song)
"Headspin" is a song by unsigned Canadian band Rise Electric, which is fronted by "" winner Lukas Rossi.

 The song was released on Rock Star Supernova's self-titled debut album.

 It was released as the third single from the album in early 2007.

 Rossi performed "Headspin" three times while on "Rock Star: Supernova".

 Following the Rock Star Supernova tour Luke Rossi released an acoustic version of the song which is featured on his album "Love & Lust".
</item 10>

<item 11>
Brand New Love Affair (song)
"Brand New Love Affair," sometimes alternatively listed as "Brand New Love Affair (Parts I and II)", is a song written by James Pankow for the group Chicago and
recorded for their album Chicago VIII.

 The song peaked at #61 on the charts.

 Guitarist Terry Kath sings the first half while bassist Peter Cetera sings the second half.

 Keyboardist Robert Lamm played the distinctive Fender Rhodes electric piano on the song—the intro particularly showcases its lush vibrato bell-like sound.
</item 11>

<item 12>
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
</item 12>

<item 13>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 13>

<item 14>
Rock Star Supernova
Rock Star Supernova was a reality television-formed supergroup consisting of drummer Tommy Lee (Mötley Crüe), bassist Jason Newsted (ex-Metallica), guitarist
Gilby Clarke (ex-Guns N' Roses) and singer Lukas Rossi.

 The band was formed during the second season of the Rock Star Reality TV series which was called .
</item 14>

<item 15>
Luther Campbell
Luther Roderick Campbell (born December 22, 1960), also known as Luke Skyywalker and simply Luke, is an American record label owner, rap performer, promoter,
and actor.

 He is best known as a one-time member and leader of rap group 2 Live Crew, and star of his own short-lived show on VH1, "Luke's Parental Advisory".

 As a result of one of the group's songs, which used a parody of Roy Orbison's "Oh, Pretty Woman", Campbell was party to "Campbell v. Acuff-Rose Music, Inc.",
which was argued in front of the U.S. Supreme Court.
</item 15>

<item 16>
Sandy Rothman
Sandy Rothman (born January 30, 1946, Miami, Florida) is a San Francisco Bay Area bluegrass multi-instrumentalist and record producer.

 He plays mandolin, dobro and banjo, and he also sings.

 Rothman was a friend and colleague of Grateful Dead bandleader Jerry Garcia, and a member of the Jerry Garcia Acoustic Band.

 He played bluegrass with Garcia and David Nelson as the Black Mountain Boys in 1964, and has played with Bill Monroe and his Blue Grass Boys, Earl Taylor, Red
Allen, Jimmie Skinner, Larry Sparks, the Kentucky Colonels, Country Joe McDonald, Kathy Kallick and Clarence White, among other musicians.

 He has been described as "one of the chief biscuits when and where bluegrass music is discussed, scribed, or performed in northern California."
</item 16>

<item 17>
Mike Mattison
Mike Mattison is an American musician and vocalist of the Grammy Award-winning blues rock/soul group, the Tedeschi Trucks Band, as well as lead vocalist and
co-founder of the blues rock trio Scrapomatic.

 Mattison's vocal sound has been described as "strong," with an "expressive blues voice".

 As lead vocalist of Scrapomatic, he picked up a nomination for Minnesota Music Awards best male vocalist, and both he and co-founder Paul Olsen were also
nominated for best R&B Group.

 Mattison was previously the lead vocalist of the Grammy Award winning Derek Trucks Band and has been a main songwriter of all three bands.

 He is also an active essayist who publishes on music and poetry.

 Since 2013 Mattison and Ernest Suarez have edited “Hot Rocks: Songs and Verse,” an ongoing feature in Five Points: A Journal of Literature and Art.
</item 17>

<item 18>
Ted Kooshian
Ted Kooshian (born October 8, 1961) is an American jazz pianist, keyboardist, and composer, who has performed with Aretha Franklin, Chuck Berry, Marvin
Hamlisch, Sarah Brightman, Il Divo, and Blood, Sweat, and Tears.

 Kooshian has played in many Broadway pit orchestras, and has been a member of the Ed Palermo Big Band since 1994.

 Originally from San Jose, California, Kooshian has been performing since the 1980s.
</item 18>

<item 19>
Leonard Schrader
Leonard Schrader (November 30, 1943 – November 2, 2006) was an American screenwriter and director, most notable for his ability to write Japanese language films
and for his many collaborations with his brother, Paul Schrader.

 He earned an Academy Award Nomination for the screenplay he wrote for the film "Kiss of the Spider Woman".
</item 19>

<item 20>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 20>
=== END ITEM id=578a95e0aef64854 ===

=== ITEM id=42fd3c241ef570e2 ===
Gold sentences and facts:
Sentence 0: The Basset Bleu de Gascogne (] ), also known as the Blue Gascony Basset, is a long-backed, short legged breed of dog of the hound type.
  Fact 0.0: The Basset Bleu de Gascogne is also known as the Blue Gascony Basset.
  Fact 0.1: The Basset Bleu de Gascogne is a long-backed, short-legged breed of dog.
  Fact 0.2: The Basset Bleu de Gascogne is a dog of the hound type.
Sentence 1:  A French native breed, it is rare outside of its homeland.
  Fact 1.0: The Basset Bleu de Gascogne is a French native breed.
  Fact 1.1: The Basset Bleu de Gascogne is rare outside of its homeland.
Sentence 2: The Bulldog is a medium-sized breed of dog commonly referred to as the English Bulldog or British Bulldog.
  Fact 2.0: The Bulldog is a medium-sized breed of dog.
  Fact 2.1: The Bulldog is commonly referred to as the English Bulldog.
  Fact 2.2: The Bulldog is commonly referred to as the British Bulldog.

Retrieved items:
<item 1>
Chien Français Blanc et Noir
The Chien Français Blanc et Noir (FCI No.220) translated into English as the French White and Black Hound, is a breed of dog of the scenthound type, originating
in France.

 The breed is used for hunting in packs and descends from the old Hound of Saintonge type of large hunting dog.
</item 1>

<item 2>
Basset Bleu de Gascogne
The Basset Bleu de Gascogne (] ), also known as the Blue Gascony Basset, is a long-backed, short legged breed of dog of the hound type.

 The breed originated in the Middle Ages, descended from the Grand Bleu de Gascogne.

 It nearly became extinct around the early 19th century; its salvation was attributed to one Alain Bourbon.

 A French native breed, it is rare outside of its homeland.

 It is recognized internationally by the Fédération Cynologique Internationale, in the UK by The Kennel Club, and by the United Kennel Club in the United
States.

 The "bleu" of its name is a reference to its coat which has a ticked appearance.
</item 2>

<item 3>
Griffon Bleu de Gascogne
The Griffon Bleu de Gascogne (FCI No.32) Is a breed of dog of the scenthound type, originating in France, and is a versatile hunting dog, used on small and
large game, in packs or individually.

 The Griffon Bleu de Gascogne has a speckled, rough coat.
</item 3>

<item 4>
Gros Manseng
Gros Manseng (sometimes translated: Large Manseng, rarely "Big Manseng") is a white wine grape variety that is grown primarily in South West France, and is part
of the Manseng family.

 It produces dry wines in the Jurançon and Béarn regions of Southwest France.

 In Gascony it is permitted in the Pacherenc du Vic-Bilh "Appellation d'origine contrôlée" (AOC), in the Côtes de Gascogne and in the Floc de Gascogne.
</item 4>

<item 5>
Chien Français Tricolore
The Chien Français Tricolore (FCI No.219) translated into English as the French Tricolour Hound, is a breed of dog of the scenthound type, originating in
France.

 The breed is used for hunting in packs.
</item 5>

<item 6>
Landes de Gascogne Regional Natural Park
Landes de Gascogne Regional Natural Park (French: "Parc naturel régional des Landes de Gascogne") is a protected area of pine forest, wetland and oceanic
coastline located in the Aquitaine region of southwestern France.
</item 6>

<item 7>
Petit Bleu de Gascogne
The Petit Bleu de Gascogne (FCI No.31) Is a breed of dog of the scenthound type, originating in France and used for hunting in packs.

 Today's breed is the descendant of a very old type of large hunting dog.

 The Petit Bleu de Gascogne is not a small (petite) dog, the name comes from its use on small game.
</item 7>

<item 8>
Braque Francais
The Braques français are hunting dogs, from a very old type of gun dog used for pointing the location of game birds for a hunter.

 There are two breeds of Braque français, both from the south of France, the Braque français, type Gascogne (French Pointing Dog - Gascogne type, larger size)
and the Braque français, type Pyrénées (French Pointing Dog - Pyrenean type, smaller size) They are popular hunting dogs in France, but are seldom seen
elsewhere.
</item 8>

<item 9>
Côtes de Gascogne
Côtes de Gascogne is a wine-growing district in Gascony producing principally white wine.

 It is mainly located in the département of the Gers in the French region Midi-Pyrénées, and it belongs to the wine region South West France.

 The designation Côtes de Gascogne is used for a "Vin de Pays" ("country wine") produced in the Armagnac area.

 The decree of 13 September 1968 created the difference between a "Vin de Pays" and simpler table wine, the so-called "Vin de table".

 The designation "Côtes de Gascogne" obliges the producers to respect the stricter rules and production standards, which were adopted with the decree of 25
January 1982.
</item 9>

<item 10>
Grand Anglo-Français Blanc et Orange
The Grand Anglo-Français Blanc et Orange (FCI No.324) translated into English as the Great Anglo-French White and Orange Hound, is a breed of dog used in
hunting as a scenthound, usually in packs.

 It is one of the Anglo-French hound breeds which were created by crossing French scenthounds with English (Anglo) foxhounds.
</item 10>

<item 11>
Grand Anglo-Français Blanc et Noir
The Grand Anglo-Français Blanc et Noir (FCI No.323) translated into English as the Great Anglo-French White and Black Hound, is a breed of dog used in hunting
as a scenthound, usually in packs.

 It is one of the Anglo-French hound breeds which were created by crossing French scenthounds with English (Anglo) Foxhounds.
</item 11>

<item 12>
Guatemalan Dogo
Guatemalan Dogo ("Dogo Guatemalteco"), formerly known as the Guatemalan Bull Terrier ("Bullterrier Guatemalteco"), and Guatemalan Mastiff, is a Molosser-type
dog breed originating in Guatemala.

 It is neither recognized by the Fédération Cynologique Internationale (FCI) nor the American Kennel Club (AKC).

 However, it has the official national recognition of the Asociación Canofila Guatemalteca (ACANGUA) where it belongs to the Group 2.2.1 - Mastiffs.

 As the unique breed originating in Guatemala, it is also the national dog of the country.

 Nowadays it has spread to various other countries, such as the USA.
</item 12>

<item 13>
Bulldog
The Bulldog is a medium-sized breed of dog commonly referred to as the English Bulldog or British Bulldog.

 Other scent-hound breeds include the Small Greek Domestic Dog, Irish Wolfhound, Bluetick Coonhound, Finnish Lapphund, and the Basset Hound.

 The Bulldog is a muscular, hefty dog with a wrinkled face and a distinctive pushed-in nose.

 The American Kennel Club (AKC), The Kennel Club (UK), and the United Kennel Club (UKC) oversee breeding records.

 Bulldogs were the fourth most popular purebreed in the US in 2007 according to the American Kennel Club.
</item 13>

<item 14>
Grand Bleu de Gascogne
The Grand Bleu de Gascogne (FCI No.22) is a breed of dog of the scenthound type, originating in France and used for hunting in packs.

 Today's breed is the descendant of a very old type of large hunting dog, and is an important breed in the ancestry of many other hounds.
</item 14>

<item 15>
Floc de Gascogne
The Floc de Gascogne is a regional apéritif from the Côtes de Gascogne and Armagnac regions of Sud-Ouest wine region of France.

 It is a "vin de liqueur" fortified with armagnac, the local brandy.

 It has had "Appellation d'origine contrôlée" status since 1990.
</item 15>

<item 16>
Picardy Spaniel
The Picardy Spaniel is a breed of dog developed in France for use as a gundog.

 It is related to the Blue Picardy Spaniel, and still has many similarities, but the Picardy Spaniel is the older of the two breeds.

 It is thought to be one of the two oldest continental spaniel breeds and was favoured by the French nobility, remaining popular for hunting after the French
Revolution due to its weather resistant coat that enabled it to hunt in a variety of conditions and terrain.

 However its popularity waned following the influx of English hunting breeds in the early 20th century.

 Slightly smaller than an English Setter but larger than most of its spaniel cousins, it has no major health issues although as with many breeds with pendulous
ears, it can be prone to ear infections.
</item 16>

<item 17>
Chien Français Blanc et Orange
The Chien Français Blanc et Orange (FCI No.316) is a breed of dog of the scenthound type, originating in France.

 The breed is used for hunting in packs and descends from the old Hound of Saintonge type of large hunting dog.
</item 17>

<item 18>
Ariegeois
The Ariegeois is a breed of dog from the "département" of Ariège in the Midi-Pyrenées region of southern France.

 It is a medium-sized pack-hunting scenthound deriving from crossing of Grand Bleu de Gascogne and Grand Gascon-Saintongeois hounds with local Briquet dogs.

 It is used both as a courser and for driving game to waiting guns.

 While most successful with hares, it is also used for hunting deer and boar.

 It is distinguished by its friendly nature with other hounds and affection for human companions.
</item 18>

<item 19>
Belgian Shepherd
The Belgian Shepherd (also known as the Belgian Sheepdog or Chien de Berger Belge) is a breed of medium-to-large-sized herding dog.

 It originated in Belgium and is similar to other sheep herding dogs from that region, including the Dutch Shepherd, the German Shepherd, the Briard, and
others.

 Four types have been identified by various registries as separate breeds or varieties: Groenendael, Laekenois, Tervuren, and Malinois.
</item 19>

<item 20>
English Springer Spaniel
The English Springer Spaniel is a breed of gun dog in the Spaniel family traditionally used for flushing and retrieving game.

 It is an affectionate, excitable breed with a typical lifespan of twelve to fourteen years.

 They are very similar to the Welsh Springer Spaniel and are descended from the Norfolk or Shropshire Spaniels of the mid-19th century; the breed has diverged
into separate show and working lines.

 The breed suffers from average health complaints.

 The show-bred version of the breed has been linked to "rage syndrome", although the disorder is very rare.

 It is closely related to the Welsh Springer Spaniel and very closely to the English Cocker Spaniel; less than a century ago, springers and cockers would come
from the same litter.

 The smaller "cockers" hunted woodcock while the larger littermates were used to flush, or "spring," game.

 In 1902, The Kennel Club recognized the English Springer Spaniel as a distinct breed.

 They are used as sniffer dogs on a widespread basis.

 The term "Springer" comes from the historic hunting role, where the dog would flush (spring) birds into the air.
</item 20>
=== END ITEM id=42fd3c241ef570e2 ===

=== ITEM id=d9b8df53e0f1fe2e ===
Gold sentences and facts:
Sentence 0: Julia Compton Moore (February 10, 1929April 18, 2004) was the wife of Lieutenant General (Ret.)
  Fact 0.0: Julia Compton Moore's dates are February 10, 1929 to April 18, 2004.
  Fact 0.1: Julia Compton Moore was the wife of Lieutenant General (Ret.).
Sentence 1:  Hal Moore, a United States Army officer.
  Fact 1.0: Hal Moore is a United States Army officer.
Sentence 2: Harold Gregory "Hal" Moore, Jr. (February 13, 1922 – February 10, 2017) was a United States Army lieutenant general and author.
  Fact 2.0: Harold Gregory "Hal" Moore, Jr. lived from February 13, 1922 to February 10, 2017.
  Fact 2.1: Harold Gregory "Hal" Moore, Jr. was a United States Army lieutenant general.
  Fact 2.2: Harold Gregory "Hal" Moore, Jr. was an author.
Sentence 3:  He was a recipient of the Distinguished Service Cross, which is the U.S. military's second highest decoration for valor, and was the first of his West Point class (1945) to be promoted to brigadier general, major general, and lieutenant general.
  Fact 3.0: Hal Moore was a recipient of the Distinguished Service Cross.
  Fact 3.1: The Distinguished Service Cross is the U.S. military's second highest decoration for valor.
  Fact 3.2: Hal Moore was the first of his West Point class (1945) to be promoted to brigadier general.
  Fact 3.3: Hal Moore was the first of his West Point class (1945) to be promoted to major general.
  Fact 3.4: Hal Moore was the first of his West Point class (1945) to be promoted to lieutenant general.

Retrieved items:
<item 1>
Frank A. Armstrong
Frank Alton Armstrong Jr. (May 24, 1902 – August 20, 1969) was a lieutenant general of the United States Air Force.

 As a brigadier general in the United States Army Air Forces during World War II, he was the inspiration for the main character in the novel and subsequent
film, "Twelve O'Clock High."

 After the war, he held a variety of senior leadership positions prior to and following the establishment of the USAF as an independent service in 1947.

 Promoted to major general in 1950, he advanced to lieutenant general in 1956 and retired at that rank in 1962.
</item 1>

<item 2>
Charles Pede
Lieutenant General Charles N. Pede is a military lawyer who currently serves as the 40th Judge Advocate General of the United States Army.

 General Pede was promoted from the rank of Brigadier General to the rank of Lieutenant General, bypassing the rank of Major General on July 26, 2017.
</item 2>

<item 3>
Anna Harrison
Anna Tuthill Symmes Harrison (July 25, 1775 – February 25, 1864), wife of President William Henry Harrison and grandmother of President Benjamin Harrison, was
nominally First Lady of the United States during her husband's one-month term in 1841, but she never entered the White House.

 At the age of 65 years during her husband's presidential term, she is the oldest woman ever to become First Lady, as well as having the distinction of holding
the title for the shortest length of time, and the first person to be widowed while holding the title.

 She was the last First Lady to have been born in British America.
</item 3>

<item 4>
Andrew Davis Bruce
Lieutenant General Andrew Davis Bruce (September 14, 1894 – July 28, 1969) was an American academic and soldier who served as the third president of the
University of Houston.

 He retired from the United States Army in 1954 as a lieutenant general after seeing action in both World War I and World War II and founding Fort Hood, Texas.

 Three countries, France, the Philippines, and the United States, awarded him service medals, including the Distinguished Service Cross, the U.S. Army's second
highest military decoration.

 Bruce is interred in Arlington National Cemetery.
</item 4>

<item 5>
Wayne W. Lambert
Wayne W. Lambert (born 1936) was an Air force Brigadier General (United States).

 He attended the United States Military Academy at West Point, New York, after already having served a year in the US Army.

 Lambert graduated from the Academy in 1959 and was commissioned a 2nd Lieutenant in the USAF that same year.

 He trained as a bomber pilot, receiving his Aviator badge in 1960.

 He has logged over 5,800 flying hours with the US Air Force.

 A seasoned combat veteran, Lambert flew over 225 combat missions in South East Asia as a B-52 crew member.

 He was awarded the Distinguished Flying Cross (United States) and received 10 awards of the Air Medal for his service during the Vietnamese War.

 After serving in a succession of lesser command positions, Lambert was promoted to the rank of Brigadier General in 1983, assuming command of the former
Strategic Air Command’s 7th Air Division, headquartered then at Ramstein Air Base in West Germany, and overseeing SAC operations throughout the European
theater.

 The Brigadier General retired from the US Air Force in 1989.
</item 5>

<item 6>
List of Generalobersts
Generaloberst, in English Colonel General, was, in Germany and Austria-Hungary—the German "Reichswehr" and "Wehrmacht", the Austro-Hungarian Common Army, and
the East German National People's Army, as well as the respective police services—the second highest general officer rank, ranking above full general but below
general field marshal.

 It was equivalent to "Generaladmiral" in the "Kriegsmarine" until 1945, or to Flottenadmiral in the "Volksmarine" until 1990.

 The rank was the highest ordinary military rank and the highest military rank awarded in peacetime; the higher rank of general field marshal was only awarded
in wartime by the head of state.

 In general, a Generaloberst had the same privileges as a general field marshal.
</item 6>

<item 7>
Myron F. Diduryk
Myron F. Diduryk (July 15, 1938 to April 24, 1970) was a Ukrainian-American United States Army Major, who played a key role as an infantry company commander in
the Battle of Ia Drang, the first major battle of the Vietnam War.

 His exploits in that battle were described by Hal Moore in, "We Were Soldiers Once and Young".

 Moore said that Diduryk was, “… the finest battlefield company commander I had ever seen, bar none.”

 Diduryk was killed in action on his second tour in Vietnam.
</item 7>

<item 8>
Julia Compton Moore
Julia Compton Moore (February 10, 1929April 18, 2004) was the wife of Lieutenant General (Ret.)

 Hal Moore, a United States Army officer.

 Her efforts and complaints in the aftermath of the Battle of Ia Drang prompted the U.S. Army to set up survivor support networks and casualty notification
teams consisting of uniformed officers, which are still in use.
</item 8>

<item 9>
Richard E. Cavazos
Richard Edward Cavazos (born January 31, 1929), a Korean War recipient of the Distinguished Service Cross as a first lieutenant, who advanced in rank to become
the United States Army's first Hispanic four-star general.

 During the Vietnam War, as a lieutenant colonel, Cavazos was awarded a second Distinguished Service Cross.

 In 1976, Cavazos became the first Mexican American to reach the rank of brigadier general in the U.S. Army.

 Cavazos served with great distinction for thirty-three years, with his final command as head of the U.S. Army Forces Command.
</item 9>

<item 10>
Louisa Adams
Louisa Catherine Johnson Adams (February 12, 1775 – May 15, 1852), wife of John Quincy Adams, was First Lady of the United States from 1825 to 1829.

 The daughter of the American Consul in London, she was the first First Lady to be born outside the United States, or outside areas that were later to become
part of the United States, such as the Thirteen Colonies – a distinction that would not be replicated until 192 years later by Melania Trump.
</item 10>

<item 11>
John F. Anderson
John Francis Anderson was an officer in the Union Army during the American Civil War.

 When the war broke out, Anderson who was the son of Maine's former Governor Hugh J. Anderson was initially commissioned First Lieutenant in the militia; and on
September 2, 1861, Anderson became the adjutant of the 24th Regiment Massachusetts Volunteer Infantry.

 He was appointed to Maj. Gen. John G. Foster's staff as a major and an aide-de-camp on June 9, 1863 and served with that officer for most of the remainder of
the war, resigning on March 27, 1865.

 On December 11, 1866, President Andrew Johnson nominated Major Anderson to the honorary grade of brevet brigadier general, to rank from March 13, 1865 and the
United States Senate confirmed the award on February 6, 1867.
</item 11>

<item 12>
Benedict Arnold
Benedict Arnold (January 14, 1741 [O.S. January 3, 1740] June 14, 1801) was a general during the American Revolutionary War, who fought for the American
Continental Army, and later defected to the British Army.

 While a general on the American side, he obtained command of the fortifications at West Point, New York (which after 1802 would become the site of the U.S.
Military Academy), overlooking the cliffs at the Hudson River (upriver from British-occupied New York City), and planned to surrender them to British forces.

 This plan was exposed in September 1780.

 He was commissioned into the British Army as a brigadier general.
</item 12>

<item 13>
Major general (United States)
In the United States Army, United States Marine Corps, and United States Air Force, major general is a two-star general-officer rank, with the pay grade of O-8.

 Major general ranks above brigadier general and below lieutenant general.

 A major general typically commands division-sized units of 10,000 to 15,000 soldiers.

 Major general is equivalent to the two-star rank of rear admiral in the United States Navy and United States Coast Guard and is the highest permanent rank
during peacetime in the uniformed services.

 (The higher ranks are temporary ranks linked to specific positions, although virtually all officers who have been promoted to those ranks are approved to
retire at their highest earned rank.)
</item 13>

<item 14>
Distinguished Service Cross (United States)
The Distinguished Service Cross is the second highest military award that can be given to a member of the United States Army (and previously, the United States
Army Air Forces and the United States Air Force), for extreme gallantry and risk of life in actual combat with an armed enemy force.

 Actions that merit the Distinguished Service Cross must be of such a high degree that they are above those required for all other U.S. combat decorations but
do not meet the criteria for the Medal of Honor.

 The Distinguished Service Cross is equivalent to the Navy Cross (Navy and Marine Corps), the Air Force Cross (Air Force), and the Coast Guard Cross (Coast
Guard).
</item 14>

<item 15>
Hal Moore
Harold Gregory "Hal" Moore, Jr. (February 13, 1922 – February 10, 2017) was a United States Army lieutenant general and author.

 He was a recipient of the Distinguished Service Cross, which is the U.S. military's second highest decoration for valor, and was the first of his West Point
class (1945) to be promoted to brigadier general, major general, and lieutenant general.
</item 15>

<item 16>
List of current United States first spouses
In the United States, the first spouse (first lady for women, first gentleman for men) is the term used to refer to the spouse of a chief executive - that is,
of the spouse of the President of the United States (the First Lady of the United States and the First Gentleman of the United States) and the spouses of the
governors of the 50 U.S. states and U.S. territories (Guam, Northern Mariana Islands, Puerto Rico, American Samoa, and the United States Virgin Islands) and the
spouse of the mayor of the District of Columbia.

 (The spouses of many mayors are often called the "first lady" or "first gentleman" of the city as well, and the use of the terms sometimes extends even to the
spouses of college presidents).
</item 16>

<item 17>
Matthew Ridgway
General Matthew Bunker Ridgway (March 3, 1895 – July 26, 1993) was the 19 Chief of Staff of the United States Army.

 He served with great distinction during World War II, where he was the Commanding General (CG) of the 82nd Airborne Division, leading it in action in Sicily,
Italy and Normandy, before taking command of the newly formed XVIII Airborne Corps in August 1944, holding this post until the end of the war, commanding it in
the Battle of the Bulge, Operation Varsity and the Western Allied invasion of Germany.
</item 17>

<item 18>
Mark E. Mitchell
Mark E. Mitchell is the current Acting Assistant Secretary of Defense for Special Operations and Low-Intensity Conflict of the United States Department of
Defense.

 A retired Colonel, Mitchell was the first member of the United States Army to be awarded the Distinguished Service Cross during the War in Afghanistan and was
the first to receive the award since the Vietnam War.

 In 2003, he received the award for his actions during the Battle of Qala-i-Jangi, which took place in late November – early December 2001.
</item 18>

<item 19>
Loreta Janeta Velázquez
Loreta Janeta Velázquez (June 26, 1842 – 1923), was a Cuban-born woman who masqueraded as a male Confederate soldier during the American Civil War.

 After her soldier husband's accidental death, she enlisted in the Confederate States Army in 1861.

 She then fought at Bull Run, Ball's Bluff, and Fort Donelson, but was discharged when her gender was discovered while in New Orleans.

 Undeterred, she reenlisted and fought at Shiloh, until unmasked once more.

 She then became a Confederate spy, working in both male and female guises, and as a double agent also reporting to the U.S. Secret Service.

 She remarried three more times, being widowed in each instance.

 According to William C Davis, she died in January 1923 under the name Loretta J. Beard after many years away from the public eye in a public psychiatric
facility, St. Elizabeths Hospital.

 She spied on the Union for about 5 years.
</item 19>

<item 20>
Nadja West
Nadja Y. West (born 1961) is a United States Army lieutenant general and the 44th U.S. Army Surgeon General and Commanding General of the U.S. Army Medical
Command.

 West is the first black Army Surgeon General, and was the first black female, active-duty, major general and the first black female major general in Army
Medicine.

 West is also the first Army black female lieutenant general.

 She is the highest ranking female to have graduated from the United States Military Academy.

 She received the Army Distinguished Service Medal, the Defense Superior Service Medal, the Legion of Merit, and others.
</item 20>
=== END ITEM id=d9b8df53e0f1fe2e ===

=== ITEM id=c7657821765c95dc ===
Gold sentences and facts:
Sentence 0: On the Origin of Species ( or more completely , On the Origin of Species by Means of Natural Selection , or the Preservation of Favoured Races in the Struggle for Life ) , published on 24 November 1859 , is a work of scientific literature by Charles Darwin which is considered to be the foundation of evolutionary biology . Darwin 's book introduced the scientific theory that populations evolve over the course of generations through a process of natural selection . It presented a body of evidence that the diversity of life arose by common descent through a branching pattern of evolution . Darwin included evidence that he had gathered on the Beagle expedition in the 1830s and his subsequent findings from research , correspondence , and experimentation .
  Fact 0.0: The full title of On the Origin of Species is On the Origin of Species by Means of Natural Selection, or the Preservation of Favoured Races in the Struggle for Life.
  Fact 0.1: On the Origin of Species was published on 24 November 1859.
  Fact 0.2: On the Origin of Species is a work of scientific literature by Charles Darwin.
  Fact 0.3: On the Origin of Species is considered to be the foundation of evolutionary biology.
  Fact 0.4: Charles Darwin's book On the Origin of Species introduced the scientific theory that populations evolve over the course of generations.
  Fact 0.5: The scientific theory in On the Origin of Species holds that populations evolve through a process of natural selection.
  Fact 0.6: On the Origin of Species presented a body of evidence.
  Fact 0.7: The evidence in On the Origin of Species holds that the diversity of life arose by common descent.
  Fact 0.8: The evidence in On the Origin of Species holds that this common descent follows a branching pattern of evolution.
  Fact 0.9: Charles Darwin included evidence he had gathered on the Beagle expedition in the 1830s in On the Origin of Species.
  Fact 0.10: Charles Darwin included his subsequent findings from research in On the Origin of Species.
  Fact 0.11: Charles Darwin included his subsequent findings from correspondence in On the Origin of Species.
  Fact 0.12: Charles Darwin included his subsequent findings from experimentation in On the Origin of Species.
Sentence 1: On the Origin of Species The title page of the 1859 edition of On the Origin of Species Author Charles Darwin Country United Kingdom of Great Britain and Ireland Language English Subject Natural selection Evolutionary biology Published 24 November 1859 ( John Murray ) Media type Print ( Hardback ) Pages 502 OCLC 352242 Preceded by On the Tendency of Species to form Varieties ; and on the Perpetuation of Varieties and Species by Natural Means of Selection Followed by Fertilisation of Orchids
  Fact 1.0: On the Origin of Species has the author Charles Darwin.
  Fact 1.1: On the Origin of Species has the country United Kingdom of Great Britain and Ireland.
  Fact 1.2: On the Origin of Species is written in English.
  Fact 1.3: On the Origin of Species has the subject natural selection.
  Fact 1.4: On the Origin of Species has the subject evolutionary biology.
  Fact 1.5: On the Origin of Species was published on 24 November 1859 by John Murray.
  Fact 1.6: The title page of the 1859 edition of On the Origin of Species is shown.
  Fact 1.7: The media type of On the Origin of Species is print (hardback).
  Fact 1.8: On the Origin of Species has 502 pages.
  Fact 1.9: On the Origin of Species has OCLC number 352242.
  Fact 1.10: On the Origin of Species was preceded by On the Tendency of Species to form Varieties; and on the Perpetuation of Varieties and Species by Natural Means of Selection.
  Fact 1.11: On the Origin of Species was followed by Fertilisation of Orchids.

Retrieved items:
<item 1>
On the Origin of Species
The second edition of 3,000 copies was quickly brought out on 7 January 1860 , and incorporated numerous corrections as well as a response to religious
objections by the addition of a new epigraph on page ii , a quotation from Charles Kingsley , and the phrase `` by the Creator '' added to the closing sentence
. During Darwin 's lifetime the book went through six editions , with cumulative changes and revisions to deal with counter-arguments raised . The third edition
came out in 1861 , with a number of sentences rewritten or added and an introductory appendix , An Historical Sketch of the Recent Progress of Opinion on the
Origin of Species , while the fourth in 1866 had further revisions . The fifth edition , published on 10 February 1869 , incorporated more changes and for the
first time included the phrase `` survival of the fittest '' , which had been coined by the philosopher Herbert Spencer in his Principles of Biology ( 1864 ) .
In January 1871 , George Jackson Mivart 's On the Genesis of Species listed detailed arguments against natural selection , and claimed it included false
metaphysics .
</item 1>

<item 2>
On the Origin of Species
In the 1872 sixth edition `` On '' was omitted , so the full title is The origin of species by means of natural selection , or the preservation of favoured
races in the struggle for life . This edition is usually known as The Origin of Species . The 6th is Darwin 's final edition ; there were minor modifications in
the text of certain subsequent issues . See Freeman , R.B. `` The works of Charles Darwin : an annotated bibliographical handlist . '' In Van Wyhe , John , ed .
Darwin Online : On the Origin of Species , 2002 . Jump up ^ Desmond & Moore 1991 , p. 477 . Jump up ^ `` Darwin Manuscripts ( Digitised notes on Origin ) '' .
Cambridge Digital Library . Retrieved 24 November 2014 . Jump up ^ Mayr 1982 , pp. 479 -- 480 Jump up ^ Darwin 1872 , p. xiii Jump up ^ Aristotle , Physics ,
translated by Hardie , R.P. and Gayle , R.K.
</item 2>

<item 3>
On the Origin of Species
In a survey conducted by a group of academic booksellers , publishers and librarians in advance of Academic Book Week in the United Kingdom , On the Origin of
Species was voted the most influential academic book ever written . It was hailed as `` the supreme demonstration of why academic books matter '' and `` a book
which has changed the way we think about everything '' . See also ( edit ) Book : Evolution On the Origin of Species -- full text at Wikisource of the first
edition , 1859 The Origin of Species -- full text at Wikisource of the 6th edition , 1872 Charles Darwin bibliography History of biology History of evolutionary
thought History of speciation Modern evolutionary synthesis The Complete Works of Charles Darwin Online The Descent of Man , and Selection in Relation to Sex ,
published in 1871 ; his second major book on evolutionary theory . Transmutation of species Notes ( edit ) Jump up ^ Darwin 1859 , p. iii ^ Jump up to : Freeman
1977 ^ Jump up to : The book 's full original title was On the Origin of Species by Means of Natural Selection , or the Preservation of Favoured Races in the
Struggle for Life .
</item 3>

<item 4>
On the Origin of Species
He used the term broadly , and as well as discussions of `` the several races , for instance , of the cabbage '' and `` the hereditary varieties or races of our
domestic animals and plants '' , there are three instances in the book where the phrase `` races of man '' is used , referring to races of humans . Publication
and subsequent editions ( edit ) On the Origin of Species was first published on Thursday 24 November 1859 , priced at fifteen shillings with a first printing
of 1250 copies . The book had been offered to booksellers at Murray 's autumn sale on Tuesday 22 November , and all available copies had been taken up
immediately . In total , 1,250 copies were printed but after deducting presentation and review copies , and five for Stationers ' Hall copyright , around 1,170
copies were available for sale . Significantly , 500 were taken by Mudie 's Library , ensuring that the book promptly reached a large number of subscribers to
the library .
</item 4>

<item 5>
On the Origin of Species
By 1977 , it had appeared in an additional 18 languages . Content ( edit ) Title pages and introduction ( edit ) John Gould 's illustration of Darwin 's rhea
was published in 1841 . The existence of two rhea species with overlapping ranges influenced Darwin . Page ii contains quotations by William Whewell and Francis
Bacon on the theology of natural laws , harmonising science and religion in accordance with Isaac Newton 's belief in a rational God who established a law -
abiding cosmos . In the second edition , Darwin added an epigraph from Joseph Butler affirming that God could work through scientific laws as much as through
miracles , in a nod to the religious concerns of his oldest friends . The Introduction establishes Darwin 's credentials as a naturalist and author , then
refers to John Herschel 's letter suggesting that the origin of species `` would be found to be a natural in contradistinction to a miraculous process '' : WHEN
on board HMS Beagle , as naturalist , I was much struck with certain facts in the distribution of the inhabitants of South America , and in the geological
relations of the present to the past inhabitants of that continent .
</item 5>

<item 6>
On the Origin of Species
Published anonymously . Huxley , Thomas ( 1863 ) , Six Lectures to Working Men `` On Our Knowledge of the Causes of the Phenomena of Organic Nature '' (
Republished in Volume II of his Collected Essays , Darwiniana ) , retrieved 15 December 2006 Keynes , Richard , ed. ( 2000 ) , Charles Darwin 's Zoology Notes &
Specimen Lists from HMS Beagle , Cambridge University Press , ISBN 0 - 521 - 67350 - X Kreeft , Peter ( 2001 ) , Catholic Christianity , San Francisco :
Ignatius Press , ISBN 0 - 89870 - 798 - 6 Larson , Edward J. ( 2004 ) , Evolution : The Remarkable History of a Scientific Theory , New York : Modern Library ,
ISBN 0 - 8129 - 6849 - 2 Leifchild ( 1859 ) , `` Review of ' Origin ' '' , Athenaeum ( No. 1673 , 19 November 1859 ) , retrieved 22 November 2008 Lucas , John
R.
</item 6>

<item 7>
On the Origin of Species
It would have been useless and injurious to the success of the book to have paraded without giving any evidence my conviction with respect to his origin . ''
Jump up ^ Darwin 1871 , pp. 4 -- 5 , Quote : `` During many years it has seemed to me highly probable that sexual selection has played an important part in
differentiating the races of man ; but in my ' Origin of Species ' ( first edition , p. 199 ) I contented myself by merely alluding to this belief . '' Jump up
^ Browne 2002 , pp. 376 -- 379 ^ Jump up to : van Wyhe 2008 , pp. 48 -- 49 ^ Jump up to : Bowler 2003 , pp. 177 -- 180 Jump up ^ Darwin in letters , 1860 :
Answering critics Jump up ^ Browne 2002 , pp. 102 -- 103 Jump up ^ Darwin & Costa 2009 , p. 488 ^ Jump up to : Radick 2013 , pp. 174 -- 175 Huxley & Kettlewell
1965 , p.
</item 7>

<item 8>
On the Origin of Species
Published anonymously . Murray , Andrew ( 1860 ) , `` On Mr Darwin 's Theory of the Origin of Species '' , Proceedings of the Royal Society of Edinburgh , 4 :
274 -- 291 . Owen , Richard ( 1860 ) , `` Review of Darwin 's Origin of Species '' , Edinburgh Review , 3 ( April 1860 ) : 487 -- 532 . Published anonymously .
Wilberforce , Samuel ( 1860 ) , `` ( Review of ) On the Origin of Species , by means of Natural Selection ; or the Preservation of Favoured Races in the
Struggle for Life '' , Quarterly Review , 108 ( 215 : July 1860 ) : 225 -- 264 . Published anonymously . For further reviews , see Darwin Online : Reviews &
Responses to Darwin , Darwin Online , 10 March 2009 , retrieved 18 June 2009 External links ( edit ) Wikimedia Commons has media related to The Origin of
Species .
</item 8>

<item 9>
On the Origin of Species
Saltationism Structuralism Spandrel Theistic Vitalism Teleology in biology Related Biogeography Ecological genetics Molecular evolution Phylogenetics Tree
Polymorphism Protocell Systematics Category Commons Portal WikiProject Natural history Pioneering naturalists Classical antiquity Aristotle ( History of Animals
) Theophrastus ( Historia Plantarum ) Aelian ( De Natura Animalium ) Pliny the Elder ( Natural History ) Dioscorides ( De Materia Medica ) Renaissance Gaspard
Bauhin ( Pinax theatri botanici ) Otto Brunfels Hieronymus Bock Andrea Cesalpino Valerius Cordus Leonhart Fuchs Conrad Gessner ( Historia animalium ) Frederik
Ruysch William Turner ( Avium Praecipuarum , New Herball ) John Gerard ( Herball , or Generall Historie of Plantes ) Enlightenment Robert Hooke ( Micrographia )
Antonie van Leeuwenhoek William Derham Hans Sloane Jan Swammerdam Carl Linnaeus ( Systema Naturae ) Georg Steller Joseph Banks Johan Christian Fabricius James
Hutton John Ray ( Historia Plantarum ) Comte de Buffon ( Histoire Naturelle
</item 9>

<item 10>
On the Origin of Species
Barker , Lincolniana . Darwin 's notes on the creation of On the Origin of Species digitised in Cambridge Digital Library Charles Darwin Life Darwin -- Wedgwood
family Education Voyage on HMS Beagle Inception of theory Development of theory Publication of theory Reactions to On the Origin of Species Orchids to Variation
Descent of Man to Emotions Insectivorous Plants to Worms Portraits of Darwin Religious views Health Women Writings Extracts from Letters to Henslow The Voyage
of the Beagle Zoology of the Voyage of H.M.S. Beagle The Structure and Distribution of Coral Reefs On the Tendency of Species to form Varieties ; and on the
Perpetuation of Varieties and Species by Natural Means of Selection On the Origin of Species Fertilisation of Orchids Geological Observations on South America
Geological Observations on the Volcanic Islands The Variation of Animals and Plants under Domestication The Descent of Man , and Selection in Relation to Sex
The Expression of the Emotions in Man and Animals Insectivorous Plants The Power of Movement in Plants The Formation of Vegetable Mould through the Action of
Worms Autobiography Correspondence The Life and Letters of Charles Darwin More Letters of Charles Darwin
</item 10>

<item 11>
On the Origin of Species
Wikisource has original text related to this article : On the Origin of Species Library resources about On the origin of species Online books Resources in your
library Resources in other libraries The Complete Works of Charles Darwin Online : Table of contents , bibliography of On the Origin of Species -- links to text
and images of all six British editions of The Origin of Species , the 6th edition with additions and corrections ( final text ) , the first American edition ,
and translations into Danish , Dutch , French , German , Polish , Russian and Spanish . Online Variorum , showing every change between the six British editions
. On the Origin of Species on In Our Time at the BBC . On the Origin of Species , full text with embedded audio . Victorian Science Texts Darwin Correspondence
Project Home Page , University Library , Cambridge . On the Origin of Species eBook provided by Project Gutenberg View online at the Biodiversity Heritage
Library On the Origin of Species 1860 American edition , D Appleton and Company , New York , with front insert by H.E. Barker , Lincolniana .
</item 11>

<item 12>
On the Origin of Species
He began a `` sketch '' account on 14 May 1856 , and by July had decided to produce a full technical treatise on species as his `` big book '' on Natural
Selection . His theory including the principle of divergence was complete by 5 September 1857 when he sent Asa Gray a brief but detailed abstract of his ideas .
Joint publication of papers by Wallace and Darwin ( edit ) Darwin was hard at work on the manuscript for his `` big book '' on Natural Selection , when on 18
June 1858 he received a parcel from Wallace , who stayed on the Maluku Islands ( Ternate and Gilolo ) . It enclosed twenty pages describing an evolutionary
mechanism , a response to Darwin 's recent encouragement , with a request to send it on to Lyell if Darwin thought it worthwhile . The mechanism was similar to
Darwin 's own theory . Darwin wrote to Lyell that `` your words have come true with a vengeance , ... forestalled '' and he would `` of course , at once write
and offer to send ( it ) to any journal '' that Wallace chose , adding that `` all my originality , whatever it may amount to , will be smashed '' .
</item 12>

<item 13>
On the Origin of Species
On the Origin of species - wikipedia On the Origin of species Jump to : navigation , search `` Origin of Species '' redirects here . For other uses , see Origin
of Species ( disambiguation ) . On the Origin of Species The title page of the 1859 edition of On the Origin of Species Author Charles Darwin Country United
Kingdom of Great Britain and Ireland Language English Subject Natural selection Evolutionary biology Published 24 November 1859 ( John Murray ) Media type Print
( Hardback ) Pages 502 OCLC 352242 Preceded by On the Tendency of Species to form Varieties ; and on the Perpetuation of Varieties and Species by Natural Means
of Selection Followed by Fertilisation of Orchids Part of a series on Evolutionary biology Key topics ( show ) Introduction to evolution Common descent Evidence
of common descent Processes and outcomes ( show ) Population genetics Variation Diversity Mutation Natural selection Adaptation Polymorphism Genetic drift Gene
flow Speciation Adaptive radiation Co-operation Coevolution Divergence Convergence Parallel evolution Extinction Natural history ( show ) Origin of life History
of life Timeline of evolution Human evolution Phylogeny Biodiversity Biogeography Classification Evolutionary taxonomy Cladistics Transitional fossil Extinction
event History
</item 13>

<item 14>
On the Origin of Species
December 1859 , pp. 188 -- 214 . Published anonymously . Gray , Asa ( 1860 ) , `` ( Review of ) The Origin of Species '' , Athenaeum ( 1710 : 4 August 1860 ) :
161 . Extract from Proceedings of the American Academy of Arts and Sciences 4 ( 1860 ) : 411 -- 415 . Huxley , Thomas Henry ( 1859 ) , `` Time and Life : Mr
Darwin 's Origin of Species '' , Macmillan 's Magazine , 1 : 142 -- 148 . Huxley , Thomas Henry ( 1859 ) , `` Darwin on the Origin of Species '' , The Times (
26 December 1859 ) : 8 -- 9 . Published anonymously . Jenkin , Fleeming ( 1867 ) , `` ( Review of ) The Origin of Species '' , North British Review , 46 ( June
1867 ) : 277 -- 318 . Published anonymously .
</item 14>

<item 15>
On the Origin of Species
Unlike the still - popular Vestiges , it avoided the narrative style of the historical novel and cosmological speculation , though the closing sentence clearly
hinted at cosmic progression . Darwin had long been immersed in the literary forms and practices of specialist science , and made effective use of his skills in
structuring arguments . David Quammen has described the book as written in everyday language for a wide audience , but noted that Darwin 's literary style was
uneven : in some places he used convoluted sentences that are difficult to read , while in other places his writing was beautiful . Quammen advised that later
editions were weakened by Darwin making concessions and adding details to address his critics , and recommended the first edition . James T. Costa said that
because the book was an abstract produced in haste in response to Wallace 's essay , it was more approachable than the big book on natural selection Darwin had
been working on , which would have been encumbered by scholarly footnotes and much more technical detail . He added that some parts of Origin are dense , but
other parts are almost lyrical , and the case studies and observations are presented in a narrative style unusual in serious scientific books , which broadened
its audience .
</item 15>

<item 16>
On the Origin of Species
concepts Germ theory of disease Central dogma of molecular biology Darwinism Great chain of being Hierarchy of life Lamarckism One gene -- one enzyme hypothesis
Protocell RNA world hypothesis Sequence hypothesis Spontaneous generation History Classical antiquity Aristotle Aristotle 's biology On Generation and
Corruption History of Animals Theophrastus Historia Plantarum Dioscorides De Materia Medica Galen Renaissance , Early Modern Conrad Gessner Historia animalium
Andreas Vesalius De humani corporis fabrica William Harvey De Motu Cordis Frederik Ruysch Jan Swammerdam Antonie van Leeuwenhoek Robert Hooke Micrographia
Francesco Redi Evolution 19th century Linnaeus Systema Naturae Buffon Histoire Naturelle Lamarck Philosophie Zoologique Humboldt Charles Lyell Principles of
Geology Charles Darwin On the Origin of Species The Descent of Man Gregor Mendel Alfred Russel Wallace Martinus Beijerinck Henry Walter Bates Modern synthesis
William Bateson Theodosius Dobzhansky Genetics and the Origin of Species R.A. Fisher E.B. Ford J.B.S.
</item 16>

<item 17>
On the Origin of Species
On 5 April , Darwin sent Murray the first three chapters , and a proposal for the book 's title . An early draft title page suggests On the Mutability of
Species . Murray cautiously asked Whitwell Elwin to review the chapters . At Lyell 's suggestion , Elwin recommended that , rather than `` put forth the theory
without the evidence '' , the book should focus on observations upon pigeons , briefly stating how these illustrated Darwin 's general principles and preparing
the way for the larger work expected shortly : `` Every body is interested in pigeons . '' Darwin responded that this was impractical : he had only the last
chapter still to write . In September the main title still included `` An essay on the origin of species and varieties '' , but Darwin now proposed dropping ``
varieties '' . With Murray 's persuasion , the title was eventually agreed as On the Origin of Species , with the title page adding by Means of Natural
Selection , or the Preservation of Favoured Races in the Struggle for Life . In this extended title ( and elsewhere in the book ) Darwin used the biological
term `` races '' interchangeably with `` varieties '' , meaning varieties within a species .
</item 17>

<item 18>
On the Origin of Species
The book was written for non-specialist readers and attracted widespread interest upon its publication . As Darwin was an eminent scientist , his findings were
taken seriously and the evidence he presented generated scientific , philosophical , and religious discussion . The debate over the book contributed to the
campaign by T. H. Huxley and his fellow members of the X Club to secularise science by promoting scientific naturalism . Within two decades there was widespread
scientific agreement that evolution , with a branching pattern of common descent , had occurred , but scientists were slow to give natural selection the
significance that Darwin thought appropriate . During `` the eclipse of Darwinism '' from the 1880s to the 1930s , various other mechanisms of evolution were
given more credit . With the development of the modern evolutionary synthesis in the 1930s and 1940s , Darwin 's concept of evolutionary adaptation through
natural selection became central to modern evolutionary theory , and it has now become the unifying concept of the life sciences . Contents ( hide ) 1 Summary
of Darwin 's theory 2 Background 2.1 Developments before Darwin 's theory 2.2 Inception of Darwin 's theory 2.
</item 18>

<item 19>
On the Origin of Species
Darwin made extensive revisions to the sixth edition of the Origin ( this was the first edition in which he used the word `` evolution '' which had commonly
been associated with embryological development , though all editions concluded with the word `` evolved '' ) , and added a new chapter VII , Miscellaneous
objections , to address Mivart 's arguments . The sixth edition was published by Murray on 19 February 1872 as The Origin of Species , with `` On '' dropped
from the title . Darwin had told Murray of working men in Lancashire clubbing together to buy the 5th edition at fifteen shillings and wanted it made more
widely available ; the price was halved to 7 s 6 d by printing in a smaller font . It includes a glossary compiled by W.S. Dallas . Book sales increased from 60
to 250 per month .
</item 19>

<item 20>
On the Origin of Species
There was much less controversy than had greeted the 1844 publication Vestiges of Creation , which had been rejected by scientists , but had influenced a wide
public readership into believing that nature and human society were governed by natural laws . The Origin of Species as a book of wide general interest became
associated with ideas of social reform . Its proponents made full use of a surge in the publication of review journals , and it was given more popular attention
than almost any other scientific work , though it failed to match the continuing sales of Vestiges . Darwin 's book legitimised scientific discussion of
evolutionary mechanisms , and the newly coined term Darwinism was used to cover the whole range of evolutionism , not just his own ideas . By the mid-1870s ,
evolutionism was triumphant . While Darwin had been somewhat coy about human origins , not identifying any explicit conclusion on the matter in his book , he
had dropped enough hints about human 's animal ancestry for the inference to be made , and the first review claimed it made a creed of the `` men from monkeys
'' idea from Vestiges .
</item 20>
=== END ITEM id=c7657821765c95dc ===
