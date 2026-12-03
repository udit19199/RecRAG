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

=== ITEM id=5c3ec20381be59cd ===
Gold sentences and facts:
Sentence 0: Wilson Phillips is an American vocal group consisting of Carnie Wilson, Wendy Wilson, and Chynna Phillips, the daughters, respectively, of Brian Wilson of The Beach Boys and of John and Michelle Phillips of The Mamas & the Papas.
  Fact 0.0: Wilson Phillips is an American vocal group.
  Fact 0.1: Wilson Phillips consists of Carnie Wilson, Wendy Wilson, and Chynna Phillips.
  Fact 0.2: Carnie Wilson and Wendy Wilson are daughters of Brian Wilson of The Beach Boys.
  Fact 0.3: Chynna Phillips is a daughter of John and Michelle Phillips of The Mamas & the Papas.
Sentence 1: Victim of Romance is singer and songwriter Michelle Phillips' first and only solo album, and was released in February 1977 (see 1977 in music). The record was unsuccessful and Phillips (previously with The Mamas & the Papas) then favored her acting career. The front cover photography was by Terry O'Neill.
  Fact 1.0: Victim of Romance is the first and only solo album of singer and songwriter Michelle Phillips.
  Fact 1.1: Victim of Romance was released in February 1977.
  Fact 1.2: Victim of Romance was unsuccessful.
  Fact 1.3: Michelle Phillips favored her acting career after Victim of Romance.
  Fact 1.4: Michelle Phillips was previously with The Mamas & the Papas.
  Fact 1.5: The front cover photography of Victim of Romance was by Terry O'Neill.

Retrieved items:
<item 1>
Kamilla and the Thief
Kamilla and the Thief ("Kamilla og Tyven") is a Norwegian family movie from 1988 directed by Grete Salomonsen and produced by her husband Odd Hynnekleiv. The
movie is an adaption from a Norwegian children's novel by Kari Vinje, and is the first feature film of renowned Norwegian actor Dennis Storhøi and also stars
1980s pop idol Morten Harket in a minor role. "Kamilla and the Thief" was a huge success in Norway, selling half a million tickets (in a country of about 4
million people). It was so popular that a sequel was made, Kamilla and the Thief II, which was released the year after. In 2005 both movies were digitally
restored and released on DVD.
</item 1>

<item 2>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 2>

<item 3>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 3>

<item 4>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 4>

<item 5>
Casper (film)
Christina Ricci as Kathleen ``Kat ''Harvey, Dr. James Harvey's 13 - year - old daughter and Casper's love interest, who has lost her mother and wants to make a
friend.
</item 5>

<item 6>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 6>

<item 7>
Colleen Ballinger
Ballinger then purchased a new home in Encino, California. Ballinger met actor Erik Stocklin in 2016 when she cast him to play Miranda's love interest in Haters
Back Off. The couple began dating by early 2018 and confirmed the relationship publicly in June 2018. Later the same month, Ballinger announced that she and
Stocklin are engaged and expecting their first child.
</item 7>

<item 8>
The Miracle Child
The Miracle Child (French: L'enfant du miracle) is a 1932 French science fiction film based on a play of the same name by Robert Charvay and Paul Gavault. The
plot of the film centers around a widow named Blanche Montel who endeavours to find a man with whom to produce a child so that she can pretend that the child
was her late husband's and so inherit a fortune. In a scene which has been cited as particularly humorous, a few characters interrupt a Spiritualist séance and
are subsequently believed to be ghosts. Ginette Leclerc's minor role in "The Miracle Child" was one of her first acting roles in a long and successful career.
</item 8>

<item 9>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 9>

<item 10>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 10>

<item 11>
Madonna (entertainer)
Madonna was criticized for her performance of "Like a Virgin" at the first 1984 MTV Video Music Awards (VMA). She appeared on stage atop a giant wedding cake,
wearing a wedding dress and white gloves. The performance is noted by MTV as an iconic moment in VMA history. In later years, Madonna commented that she was
terrified of the performance. The next hit was "Material Girl" promoted by her video, a mimicry of Marilyn Monroe's performance of the song "Diamonds Are a
Girl's Best Friend" from the 1953 film Gentlemen Prefer Blondes. While filming this video, Madonna started dating actor Sean Penn. They married on her birthday
in 1985. Like a Virgin was certified diamond by the Recording Industry Association of America and sold more than 25 million copies worldwide. In February 1984,
according to the film director Sir Richard Attenborough, Madonna auditioned at the Royale Theatre on Broadway for a dance role in his movie version of A Chorus
Line using her birth-name of Ciccone, but he rejected her.
</item 11>

<item 12>
The Jacksons: An American Dream
- Marlon Jackson (age 7 - 9) Jacen Wilkerson - Marlon Jackson (ages 10 -- 15)
</item 12>

<item 13>
Liza and David
Liza and David was a reality television series slated to air on VH1 in 2002, featuring Liza Minnelli and her then-husband, David Gest.
</item 13>

<item 14>
Carmen Smith
Carmen Smith (born 1984) is an Australian singer/songwriter who rose to prominence after appearing in the first season of "The Voice Australia".
</item 14>

<item 15>
Del LaGrace Volcano
Del LaGrace Volcano (born July 26th, 1957) is a genderqueer artist, performer, and activist from California. A formally trained photographer, Del's work
includes installation, performance and film and interrogates the performance of gender on several levels, especially the performance of masculinity and
femininity.
</item 15>

<item 16>
Josh LaBove
Joshua Labove (born March 22, 1986 in Manhasset, New York) has often been credited in TV and film performances as a child actor in the late 1980s and 1990s.
</item 16>

<item 17>
Mama's Little Girl
"Mama's Little Girl" is a song by Paul McCartney that was taped in March 1972 during the "Red Rose Speedway" recording sessions.
</item 17>

<item 18>
Scotty Grainger
Scott ``Scotty ''Grainger, Jr. is a fictional character from the CBS soap opera The Young and the Restless. He was played by actor Blair Redford from July 2005
until January 2006. In January 2017, Soap Opera Digest announced that Daniel Hall had been recast in the role.
</item 18>

<item 19>
Romance on Film, Romance on Broadway
Romance on Film, Romance on Broadway is a 2000 album by American vocalist Michael Feinstein arranged by Alan Broadbent and John Oddo. It was Feinstein's third
album for the Concord label.
</item 19>

<item 20>
Christel Khalil
Christel Khalil Christel Adnana Mina Khalil (1987 - 11 - 30) November 30, 1987 (age 30) Los Angeles, California Occupation Actress Years active 1993 -- present
Known for The Young and the Restless as Lily Winters (2002 -- present) Spouse (s) Stephen Hensley (m. 2008 -- 2011) Children
</item 20>

<item 21>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 21>

<item 22>
Naked Dave
Naked Dave (The Naked Dave Project) refers to a series of paintings created by Laura Molina, inspired by her relationship with the late illustrator and
Rocketeer creator, Dave Stevens (1955-2008). A five-month-long relationship between the artists ended in early December, 1978 after she miscarried their child
at eleven weeks. Molina started the series in 1993 after an attempted reconciliation initiated by Stevens failed to settle things between them.
</item 22>

<item 23>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 23>

<item 24>
Dweezil Zappa
Dweezil Zappa was born in Los Angeles, California to Frank Zappa and Gail Zappa. He is the second of four siblings: his older sister, Moon, younger sister Diva
and younger brother Ahmet, and is the cousin of actress Lala Sloatman. Zappa's father was of Sicilian, Greek, Arab, and French descent, and his mother was of
French, Irish and mostly Danish ancestry.
</item 24>

<item 25>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 25>

<item 26>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 26>

<item 27>
Cosette
Cosette is a fictional character in the novel "Les Misérables" by Victor Hugo and in the many adaptations of the story for stage, film, and television. Her
birth name, Euphrasie, is only mentioned briefly. As the orphaned child of an unmarried mother deserted by her father, Hugo never gives her a surname. In the
course of the novel, she is mistakenly identified as "Ursule", "Lark", or "Mademoiselle Lanoire".
</item 27>

<item 28>
Ella Spira
Ella Spira is a composer based in London, United Kingdom. Spira co-founded the Production Company 'Sisters Grimm', alongside former Royal Ballet ballerina
Pietra Mello-Pittman. Spira writes and composes music for ballet and film, and also works as an arranger making dance remixes for popular UK artists. She was
born in Gloucester, and was mentored by film composer David Arnold.
</item 28>

<item 29>
Joey Johnson (Days of Our Lives)
Joey Johnson is a fictional character from Days of Our Lives, an American soap opera on the NBC network, currently portrayed by James Lastovic. Introduced in
2008, Joey was created by head writers Dena Higley and Victor Gialanella as the youngest child of supercouple, Steve ``Patch ''Johnson and Kayla Brady (Stephen
Nichols and Mary Beth Evans). The role was originated by siblings Brody and Jonas -- who vacated the role in 2009 when the character was written out. Child
actor, Jadon Wells appeared in the role of Joey on a recurring basis from 2012 to 2014. In 2015, the character was rapidly aged to 16 when Lastovic stepped into
the role. Joey returns having skipped out on boarding school suffering from abandonment issues. It is later revealed that Joey has secretly been conspiring with
Ava Vitali (Tamara Braun) to orchestrate Patch and Kayla's reunion. Unbeknownst to Joey, Ava is his father's ex-lover and has caused quite a bit of trouble for
Kayla and the rest of the Brady family.
</item 29>

<item 30>
Her Mother's Hope
Her Mother's Hope is a fictional romance novel written by Francine Rivers in 2010. The novel made the New York Time's Best Sellers List in April 2010.
</item 30>

<item 31>
Barbara Pittman
Barbara Pittman (April 6, 1938 – October 29, 2005) was an American singer, one of the few female singers to record at Sun Studio. As a young teenager, she
recorded some demos of songs for others. Pittman's most popular recordings include "I Need A Man" on the Sun label and "Two Young Fools In Love", released on
Sam Phillips' International label.
</item 31>

<item 32>
Elza Ibrahimova
She also composed romances, Sonatas and Quartets. The composer's works "Ey vətən" (sung by Rashid Behbudov) described Azerbaijan all over the world. She wrote
music to the hundreds of poems of Azerbaijan poets and tens of poetic examples in Russian.
</item 32>

<item 33>
Audrey Rose (novel)
Audrey Rose is a novel written by Frank De Felitta, published in 1975. about a couple confronted with the idea that their young daughter might be the
reincarnation of another man's child. The book was inspired by an incident in which De Felitta's young son began displaying unusual talents and interests,
leading an occultist to suggest to De Felitta that the child might be remembering a previous life. The book was followed by a 1982 sequel, "For Love of Audrey
Rose".
</item 33>

<item 34>
Missing You (Diana Ross song)
``Missing You ''is a song performed by Diana Ross. The third single released (in 45 - rpm format) from her 1984 album Swept Away, the song had been written,
composed, and produced by Lionel Richie as a tribute to Marvin Gaye, who was murdered by his father earlier that year.
</item 34>

<item 35>
Invisible Child
Invisible Child is a 1999 American television drama film starring Rita Wilson as a mother who imagines she has three children when she has only two. Fearing his
wife may be institutionalized because of her delusional disorder, her husband goes along with this charade as though it is perfectly normal. The 10-year-old
daughter assists her father in facilitating the delusion. The youngest child seems to really believe that he has a sister named "Maggie." They hire a nanny who
initially goes along with the family's unusual situation, but she becomes concerned about the effects on the real children and reports the family to child
protective services.
</item 35>

<item 36>
Blood Stain Child
Blood Stain Child (stylised as BLOOD STAIN CHILD) is a Japanese heavy metal band from the city of Osaka. The band's musical style combines melodic death metal
with electronic and trance. The band formed under the name "Visionquest" (stylised as "VISIONQUEST") in 1999, but changed their name to Blood Stain Child in
2000.
</item 36>

<item 37>
Karen Page
Karen's father, Dr. Paxton Page, fakes his own kidnapping and death so that he can assume the guise of the villain Death's - Head. Karen returns to her parents'
home in Fagan Corners, Vermont to investigate her father's disappearance. Daredevil follows her. In the ensuing battle between Daredevil and Death's Head,
Death's Head spills a vat of molten cobalt over Daredevil, but realizes that Karen is endangered. This brings him back to his senses, and he pushes Daredevil
and Karen to safety. He appears to die in this act of self - sacrifice, when he is coated in the molten cobalt. After the battle with Death's Head, Daredevil
reveals his true identity to Karen. She constantly fears for Matt's safety, but he can not give up fighting crime. Karen eventually leaves him and moves to
California to pursue an acting career. She finds work as an actress in a daytime soap opera.
</item 37>

<item 38>
The Skriker
The Skriker is a 1994 play by Caryl Churchill that tells the story of an ancient fairy who, during the course of the play, transforms into a plethora of objects
and people as it pursues Lily and Josie, two teenage mothers whom it befriends, manipulates, seduces and entraps. Whilst speaking English in its human
incarnations, the Skriker’s own language consists of broken and fragmented word play. Blending naturalism, horror and magical realism, it is a story of love,
loss and revenge. As with Churchill's "A Mouthful of Birds" (1986), the play explores the themes of post-natal psychosis and possession.
</item 38>

<item 39>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 39>

<item 40>
The Jacksons: An American Dream
Lawrence Hilton - Jacobs - Joseph Jackson Angela Bassett - Katherine Jackson Holly Robinson Peete - Diana Ross Margaret Avery - Martha Scruse Billy Dee Williams
- Berry Gordy Vanessa Williams - Suzanne de Passe Wylie Draper - Michael Jackson Abolade David Olatunde - Michael Jackson (baby) Alex Burrall - Michael Jackson
(ages 6 -- 8) Jason Weaver - Michael Jackson (ages 9 -- 14) Colin Steele - Jermaine Jackson Jermaine Jackson II - Jermaine Jackson (ages 10 -- 17) Terrence
Howard - Jackie Jackson Bumper Robinson - Jackie Jackson (ages 12 -- 16) Monica Calhoun - Rebbie Jackson Ebonie Smith - La Toya Jackson Kelli Martin - La Toya
Jackson (ages 8 -- 10) Angel Vargas - Tito Jackson Shakiem Jamar Evans - Tito Jackson (ages 11 -- 15) Maya Nicole Johnson - Janet Jackson Monica Allison - Hazel
Gordy Robert Redcross - Randy Jackson Nicolas Phillips - Randy Jackson (age 7 - 9) Marcus Maurice - Marlon Jackson Floyd Myers, Jr.
</item 40>

<item 41>
June Rochelle
June Rochelle is an American contemporary gospel singer, songwriter, executive media producer, editor, and talent scout from Indianapolis, Indiana. Her music
infuses gospel, soul, pop, r&b, and jazz. Her debut album, "Changing Places", garnered a Grammy ballot. Her next albums are "Play This", and "June Rochelle
Christmas" ' Rochelle is the first African-American to headline ABC's-RTV6 Circle of Lights. She was previously a backing vocalist for Diana Ross and Celine
Dion. June Rochelle is also the founder of "Good Deeds People" a "public-benefit" charity and June Rochelle Media.
</item 41>

<item 42>
Fiz Brown
Fiz initially appeared as a troubled teenager briefly fostered by Roy (David Neilson) and Hayley Cropper (Julie Hesmondhalgh) at the age of 15. She later
started working at the Underworld factory. Fiz was involved in a murder storyline in which her husband John Stape (Graeme Hawley), committed three murders and
had Fiz help him bury the bodies. She had to implicate other people in order to cover for John. She gave birth to her daughter Hope prematurely, in the live
50th anniversary episode with McAlpine becoming the first actress to act out a birth live on a soap opera.
</item 42>

<item 43>
Theo Carver
The character was created by then head writer Dena Higley and introduced as the newborn son of Salem's mayor Abe Carver and his doctor wife, Lexie Carver. Child
actors, Chase and Tyler Johnson appeared in the role from 2003 to 2004, Kavi Faquir from 2006 to 2007, and Amyrh Harris in 2007. In 2008, child actor Terrell
Ransom, Jr. stepped into the role as the character was diagnosed with autism. Theo's autism diagnosis proved to be the character's most significant storyline as
well as his close friendship with Ciara Brady. Ransom was beloved by fans and critics and also earned two Young Artist Award nominations for his portrayal of
Theo.
</item 43>

<item 44>
Remember When: The Anthology
Remember When: The Anthology is a DVD featuring a collection of live performances by Harry Chapin. It features commentary by his children Joshua and Jennifer,
as well as his widow Sandy in between some performances. There are eleven performances by Harry, and one by his daughter, Jennifer (I Wonder What Would Happen
to This World).
</item 44>

<item 45>
Madonna (entertainer)
Life with My Sister Madonna, a book by Madonna's brother Christopher, debuted at number two on The New York Times bestseller list. The book caused some friction
between Madonna and her brother, because of the unsolicited publication. Problems also arose between Madonna and Ritchie, with the media reporting that they
were on the verge of separation. Ultimately, Madonna filed for divorce from Ritchie, citing irreconcilable differences, which was finalized in December 2008.
She decided to adopt from Malawi. The country's High Court initially approved the adoption of Chifundo "Mercy" James; however, the application was rejected
because Madonna was not a resident of the country. Madonna appealed, and on June 12, 2009, the Supreme Court of Malawi granted Madonna the right to adopt Mercy
James. She also released Celebration, her third greatest-hits album and final release with Warner. It contained the new songs "Celebration" and "Revolver" along
with 34 hits spanning her career. Celebration reached number one in the UK, tying her with Elvis Presley as the solo act with most number one albums in the
British chart history.
</item 45>

<item 46>
Is She Really Going Out with Him?
``Is She Really Going Out with Him? ''is the first single released by British musician Joe Jackson in September 1978. The track, which was to achieve greater
commercial success when reissued in 1979, was included on Jackson's debut album, Look Sharp!.
</item 46>

<item 47>
One Last Time (Ariana Grande song)
The music video was filmed in early January 2015 and it also stars Matt Bennett, who was also Grande's co-star from the Nickelodeon sitcom Victorious. Max
Landis also confirmed that one of the voices of the news reporters in the beginning of the video was actress Elizabeth Gillies, who also co-starred in
Victorious with Grande and Bennett. Gillies previously appeared Grande's music video for her single ``Right There ''(2013). Around that time, Max Landis
revealed`` One Last Time'' as Grande's next single after tweeting, ``Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather
family and lovers close, one... last... time ''. The lyric video for`` One Last Time'' was released on Grande's official Vevo on February 6, 2015, at the same
time it was announced that the music video was finished. On February 12, 2015, three days before the release of the music video, Grande released a teaser of the
music video via Instagram.
</item 47>

<item 48>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 48>

<item 49>
Ricky Wilde
Ricky Wilde (born Richard James Reginald Steven Smith, 6 November 1961, sometimes credited as Ricki Wilde) is a British songwriter, musician, record producer
and brother of singer Kim Wilde, and son of the singer and actor, Marty Wilde.
</item 49>

<item 50>
Beyoncé
Beyoncé Giselle Knowles - Carter (/ biːˈjɒnseɪ /; born September 4, 1981) is an American singer, songwriter, performer, and actress. Born and raised in Houston,
Texas, Beyoncé performed in various singing and dancing competitions as a child. She rose to fame in the late 1990s as lead singer of the R&B girl - group
Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best - selling girl groups in history. Their hiatus saw Beyoncé's
theatrical film debut in Austin Powers in Goldmember (2002) and the release of her debut album, Dangerously in Love (2003). The album established her as a solo
artist worldwide, debuting at number one on the US Billboard 200 chart and earning five Grammy Awards, and featured the Billboard Hot 100 number one singles
``Crazy in Love ''and`` Baby Boy''.
</item 50>

<item 51>
This Child
This Child is the second album by Susan Aglukark, released in 1995. The album was Susan's commercial breakthrough in Canada, spawning chart hits with "O Siem"
and "Hina Na Ho (Celebration)", and making Susan the first Inuk performer ever to have a Top 40 hit.
</item 51>

<item 52>
Cry Me a River (Justin Timberlake song)
The video begins with a blonde woman, played by model and actress Lauren Hastings (allegedly portraying Britney Spears), walking out of her house hand - in -
hand with an unidentified man. The couple leaves in the woman's car (a silver Porsche) as Timberlake rolls down the window of a black Mercedes, from which he
and his friend have been watching the woman. Timberlake breaks into the house by throwing a rock through a window and proceeds through the woman's house, with
anti-gravity jumps and slides, not causing any other visible damage, except for kicking a picture frame of the woman across the living room. Then he searches
some drawers and finds a video camera, while the driver of the car, Timbaland, signals for his female accomplice in the back of the car, played by model Kiana
Bessa, to go in. She enters the house and goes with Timberlake to a bedroom, where she starts to undress and kiss him while being filmed. They stay in the
bedroom for a moment; then the accomplice exits the house but Timberlake stays.
</item 52>

<item 53>
Something to Sing About (2000 film)
Something to Sing About is a 2000 American Christian drama film directed by Charlie Jordan, and starring Irma P. Hall, Darius McCrary, Kirk Franklin, Tamera
Mowry, Rashaan Nall, and Helen Martin. It was produced by John Shepherd of World Wide Pictures. The storyline revolves around a young man, Tommy, an ex-convict
who is trying to make a more fulfilling life for himself. It was the last film appearance for theater, film and television actress Helen Martin.
</item 53>

<item 54>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 54>

<item 55>
Marilou Berry
Marilou Berry is the daughter of filmmaker Josiane Balasko (née Balašković) and sculptor Philippe Berry (né Benguigui), and the niece of actor Richard Berry.
Her mother is of Croatian descent, whereas her father is of Maghrebi Jewish descent. Uninterested in school studies, she left high school and enrolled at the
Conservatoire de Paris.
</item 55>

<item 56>
Pitch Perfect 3
The Bellas are left in disgrace after the incident with no hopes of winning the competition until Stacie calls the girls to inform she has given birth to a baby
girl and named her Bella. This motivates the Bellas to just perform their hearts out without trying to win. Back at the USO competition, the Bellas perform
tremendously to adoring crowds through different performances, repairing their reputation and chances to win in the process. Fergus is accepted by Amy, who
believes he came to one of their performances to see her. He accidentally reveals that he has not seen her perform at all, while confessing that he is only
trying to acquire an offshore account Amy's mother set up which contains US $180 million. After Amy shuts out Fergus again, Chicago and Zeke escort her away
from her father, who swears revenge on her. Meanwhile, only Beca is asked personally by DJ Khaled to open for him, disregarding the other Bellas. Beca politely
declines the offer and leaves to her room. Later, the Bellas are taken away by a Frenchman in a dark grey van out onto a yacht in a nearby harbor.
</item 56>

<item 57>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 57>

<item 58>
Alyvia Alyn Lind
Alyvia Alyn Lind is an American child actress. She is best known for roles of Faith Newman on the CBS daytime soap opera The Young and the Restless since 2011,
and young 9 - year - old Dolly Parton in the made - for - television movies Dolly Parton's Coat of Many Colors and Christmas of Many Colors: Circle of Love.
</item 58>

<item 59>
List of American Horror Story: Roanoke characters
Cricket Marlowe (portrayed by Leslie Jordan in My Roanoke Nightmare) is a famous medium who assists Lee in finding her lost daughter, Flora. Hailing from New
Orleans, Cricket has assisted on several missing persons cases with the FBI who first discovered his gift when he was nine and found keys for his grandmother.
After intercepting that there was a lost child on Roanoke Island, Cricket arrives at Shelby, Lee, and Matt's home, offering his assistance in the search for
Flora. While Lee initially was n't convinced Cricket could be of any use, she is persuaded of his abilities when he correctly identifies the place in her her
and Lee found Flora when she was hiding, as well as identifying Priscilla, an entity in which Flora had been in contact with, of which nobody knew what it was.
He summons the Butcher to learn of Flora's whereabouts, and is informed that she is being hidden by Priscilla so the Butcher wo n't kill her.
</item 59>

<item 60>
Lina Medina
Medina has never revealed the father of the child nor the circumstances of her impregnation. Escomel suggested that she might not actually know herself, as she
"couldn't give precise responses". Lina's father was arrested on suspicion of child sexual abuse, but he was released due to lack of evidence and the biological
father was never identified. Her son grew up healthy. He died in 1979 at the age of 40.In young adulthood, Medina worked as a secretary in the Lima clinic of
Lozada, which gave her an education and helped put her son through high school. She married Raúl Jurado, who fathered her second son in 1972. As of 2002, they
lived in a poor district of Lima known as "Chicago Chico". She refused an interview with Reuters that year, just as she had turned away many reporters in years
past.
</item 60>

<item 61>
Angel (Sarah McLachlan song)
``Angel ''is a song by Canadian singer - songwriter Sarah McLachlan about the heroin overdose death of Jonathan Melvoin (1961 - 1996), the Smashing Pumpkins
touring keyboard player. as McLachlan explained on VH1 Storytellers. The song first appeared on Surfacing, the Canadian singer's 1997 album. It is sometimes
mistitled as`` In the Arms of an Angel'' or ``Arms of the Angel ''.
</item 61>

<item 62>
Crystal Kay
After releasing her debut single "Eternal Memories" (1999) Crystal Kay gained fame for her third studio album, "Almost Seventeen" (2002), which debuted at
number 2 on the Japanese Oricon charts. "Almost Seventeen" eventually sold over 400,000 copies and was certified platinum by the Recording Industry Association
of Japan. Crystal Kay, formerly signed to Epic Records, a sub-label of Sony Music Japan for 12 years, suddenly transferred to Delicious Deli Records, a
sub-label of Universal Music Japan in 2011.
</item 62>

<item 63>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 63>

<item 64>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 64>

<item 65>
Frances Bean Cobain
Frances Bean Cobain (born August 18, 1992) is an American visual artist and model. She is the only child of Nirvana frontman Kurt Cobain and Hole frontwoman
Courtney Love.
</item 65>

<item 66>
Shelby Corcoran
Shelby Corcoran is a recurring fictional character from the Fox musical comedy-drama series "Glee". Portrayed by actress Idina Menzel, Shelby was introduced in
the fourteenth episode of the show as the coach of Vocal Adrenaline, a rival show choir to New Directions, the show's primary musical group. Fans had lobbied
for Menzel to be cast as Rachel Berry's (Lea Michele) biological mother, due to the strong physical resemblance between Menzel and Michele. After it is revealed
that Shelby is, in fact, Rachel's biological mother, Shelby discloses that she had signed a contract that stated that she could not seek out her daughter until
she was eighteen. She tells Rachel that instead of trying to act like mother and daughter, they should just be grateful that they have met, and maintain their
distance.
</item 66>

<item 67>
The Secret Daughter
The Secret Daughter is an Australian television drama series which premiered on the Seven Network on 3 October 2016. The series is written by Justin Monjo, Greg
Haddrick, Louise Bowes and Keith Thompson and directed by Leah Purcell, Geoff Bennett and Paul Moloney. The drama centres around part - time country pub singer
Billie Carter (Jessica Mauboy), who has a chance meeting with a wealthy city hotelier and rediscovers information about her family and history. The second
season premiered on 8 November 2017.
</item 67>

<item 68>
Scars (Papa Roach song)
"Scars" is the second single from the band Papa Roach's fourth album, "Getting Away with Murder", and seventh released single in total. As with several of their
other songs, Papa Roach has performed "Scars" live with Spanish lyrics.
</item 68>

<item 69>
Jacoby Shaddix
Shaddix served as the host of the MTV show "Scarred" for the entirety of the show's cycle, presenting both seasons and all 20 episodes of the show, which
spanned from April 10 to September 18, 2007. Shaddix would ultimately leave the show due to touring demands with Papa Roach. The name of the show was based on
the Papa Roach song "Scars".
</item 69>

<item 70>
Andy Barclay
Andy Barclay Child's Play character Andy in Child's Play 2 First appearance Child's Play Created by Don Mancini Portrayed by Alex Vincent (1 - 2, 6 - 7) Justin
Whalin (3) Information Full name Andrew William Barclay Gender Male Family Karen Barclay (mother) Mr. Barclay (deceased father) Michael Norris (stepfather) Kyle
(foster sister) Phil Simpson (deceased foster father) Joanne Simpson (deceased foster mother) Nationality American
</item 70>

<item 71>
Beyoncé
Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable",
and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther
(2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce
(2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies
(Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in
tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by
its experimental production and exploration of darker themes.
</item 71>

<item 72>
Marla Adams
Marla Adams (born August 28, 1938; Ocean City, New Jersey) is an American television actress, best known for her roles as Belle Clemens on The Secret Storm,
from 1968 to 1974, and as Dina Abbott Mergeron on The Young and the Restless. As Belle Clemens, she was the show's reigning villainess for the last years of its
run, stopping at almost nothing to destroy the life of the show's leading heroine, Amy Ames. Like Vicky and Dorian later on One Life to Live, the two rivals
were at one time related through marriage. As Dina Abbott on The Young and the Restless from 1983 to 1986, in 1991 and again in 1996, she caused major
disruptions in the lives of her three children and ex-husband John Abbott and his wife Jill. She reprised her role as Dina for three episodes on The Young and
the Restless in 2008 when Katharine Chancellor was presumed dead. In May 2017, Adams returned to The Young and the Restless. The following March, Adams'
performance garnered her an Emmy Nomination for Best Supporting Actress.
</item 72>

<item 73>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 73>

<item 74>
The Bodyguard (1992 film)
Frank, Rachel, Rachel's driver Henry (Christopher Birt), Rachel's son Fletcher (DeVaughn Nixon), and her sister Nicki (Michele Lamar Richards) then travel to a
large lakefront cabin in the mountains, the home of Frank's father, Herb (Ralph Waite). The next day, Fletcher is almost killed when a bomb explodes inside the
boat he rode moments before. After finding footprints around the cabin and sabotaged automobiles, Frank realizes that Rachel's stalker has followed them. After
securing the house for the night, Frank learns that Rachel's obsessive stalker and the person trying to kill her are not the same person. Angry and drunk, Nicki
admits that during a drug - induced fit of jealousy she hired a hitman to kill Rachel, but that the letters from the stalker came before that. However, she can
not call it off because she does not know the killer's identity.
</item 74>

<item 75>
Cry Me a River (Justin Timberlake song)
As the blonde woman returns, he follows her around the house and hides in a closet as she showers. He gets closer to her and touches the glass surrounding the
shower. The blonde woman senses someone in the room and turns around, but Timberlake is gone. She leaves the bathroom and goes into her bedroom, where the video
he made with his new lover plays on the television.
</item 75>

<item 76>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 76>

<item 77>
James Cottriall
James Cottriall (born 1 January 1986, Stratford upon Avon) is an English musician, currently living in Los Angeles, California. He became famous throughout
Austria with the success of his first single, "Unbreakable", which spent twenty weeks in the Austrian top 40 charts in summer 2010. "Unbreakable" was nominated
for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
</item 77>

<item 78>
Megan McCafferty
Megan Fitzmorris McCafferty (born 1973) is an American author known for "The New York Times" bestselling Jessica Darling series of young adult novels published
between 2001 and 2009. McCafferty gained international attention in 2006 when novelist Kaavya Viswanathan was accused of plagiarizing the first two Jessica
Darling novels.
</item 78>

<item 79>
The Phantom of the Opera
In Paris in the 1880s, the Palais Garnier opera house is believed to be haunted by an entity known as the Phantom of the Opera, or simply the Opera Ghost. A
stagehand named Joseph Buquet is found hanged and the rope around his neck goes missing. At a gala performance for the retirement of the opera house's two
managers, a young little - known Swedish soprano, Christine Daaé, is called upon to sing in the place of the Opera's leading soprano, Carlotta, who is ill, and
her performance is an astonishing success. The Vicomte Raoul de Chagny, who was present at the performance, recognizes her as his childhood playmate and recalls
his love for her. He attempts to visit her backstage, where he hears a man complimenting her from inside her dressing room. He investigates the room once
Christine leaves, only to find it empty.
</item 79>

<item 80>
The Vet's Daughter
"The Vet's Daughter" is the fictional tale of Alice Rowlands, the daughter of a South London veterinarian in the Edwardian era. Alice's father is a bully who
rules their repressed house through terror. Alice's frail mother dies and is swiftly replaced in the family home by her father's brash and sexually savvy new
girlfriend. The confusion and abuse heaped on Alice combined with her ultimate optimism lead to her discovering her own occult powers, with disastrous results.
The quality of the writing and of that "innocent eye which observes with childlike simplicity the most fantastic or the most ominous occurrence" was praised by
Graham Greene.
</item 80>

<item 81>
Getting Away with Murder (song)
"Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the
sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's
previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery
which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song
is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in
2005.
</item 81>

<item 82>
List of American Horror Story: Roanoke characters
He offers to bring Lee to her daughter, but only for $25,000, causing an enraged Matt evicts him from their property, accusing him of being a fraud. In an
attempt to prove he is n't, he displays knowledge of Lee's oldest daughter, Emily. Lee continues to seek his services, and has him negotiate the return of
Flora. He makes a deal with the Butcher that Flora will be returned if they move out of the house. While taking an Uber back to his hotel, he sees Flora run
across the road. He abandons the Uber and pursues her in the woods, but is captured by the Butcher and her acolytes, and is killed and disemboweled for their
first sacrifice.
</item 82>

<item 83>
List of show business families
Actress / director / singer Phylicia Rashād is the older sister of performer Debbie Allen, who is married to former NBA basketball player, Norm Nixon. Phylicia
Rashād is the former spouse of both Victor Willis, former lead singer of the group Village People, and former NFL football player turned sportscaster, Ahmad
Rashād. Phylicia and Ahmad Rashād are the parents of actress Condola Rashād.
</item 83>

<item 84>
Victim of Romance
Victim of Romance is singer and songwriter Michelle Phillips' first and only solo album, and was released in February 1977 (see 1977 in music). The record was
unsuccessful and Phillips (previously with The Mamas & the Papas) then favored her acting career. The front cover photography was by Terry O'Neill.
</item 84>

<item 85>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 85>

<item 86>
Kidnapping of Colleen Stan
In 1996, American rock band Elysian Fields released a song titled ``Jack in the Box ''for their debut studio album, Bleed Your Cedar, which was made available
for purchase that same year. Its lyrical content delves into Stan's experience of being imprisoned by Cameron in the box under the bed he shared with his wife,
and alludes to the power he had over her. The case inspired the name for Richard Ramirez's Texas experimental noise group Black Leather Jesus. In 2012, a short
opera piece composed by Patrik Jarlestam and Jonas Bernander was based on the kidnapping, and premiered in Stockholm, Sweden under the name of Den 4444: e dagen
(The 4444th day). Additionally, the main plot of The Poughkeepsie Tapes (2007) was based on this case. An updated version of Stan's story, Colleen Stan, The
Simple Gifts of Life by Jim Green, was published in 2009. On September 10, 2016, a television movie based on the case titled Girl in the Box premiered on
Lifetime Network; the movie was followed by a two - hour documentary called Colleen Stan: Girl in the Box.
</item 86>

<item 87>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 87>

<item 88>
Bryton James
Bryton Eric McClure (born August 17, 1986), also credited as Bryton James and Bryton, is an American actor, voice artist and singer. As a child actor, he played
Richie Crawford on the ABC / CBS sitcom, Family Matters. He currently plays Devon Hamilton on the CBS soap opera The Young and the Restless.
</item 88>

<item 89>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 89>

<item 90>
Shelby Corcoran
Shelby Corcoran is a recurring fictional character from the Fox musical comedy - drama series Glee. Portrayed by actress Idina Menzel, Shelby was introduced in
the fourteenth episode of the show as the coach of Vocal Adrenaline, a rival show choir to New Directions, the show's primary musical group. Fans had lobbied
for Menzel to be cast as Rachel Berry's (Lea Michele) biological mother, due to the strong physical resemblance between Menzel and Michele. After it is revealed
that Shelby is, in fact, Rachel's biological mother, Shelby discloses that she had signed a contract that stated that she could not seek out her daughter until
she was eighteen. She tells Rachel that instead of trying to act like mother and daughter, they should just be grateful that they have met, and maintain their
distance.
</item 90>

<item 91>
Joey (Concrete Blonde song)
``Joey ''is the ninth track from Concrete Blonde's third and most successful album Bloodletting. The song was released in 1990 and was written and sung by
Johnette Napolitano. One interpretation is that the song is about a photographer (Joey Mas) who is in love with alcohol. Napolitano mentioned in her book Rough
Mix that the song was written about her relationship with Marc Moreland of the band Wall of Voodoo (who would eventually die of kidney failure following a liver
transplant). The song was written in a cab on the way to a photo studio in Philadelphia; it was the last vocal recorded on the album due to Napolitano's
reluctance to record the lyrics, which were hard for her to deal with.
</item 91>

<item 92>
Manon Gropius
Alma Manon Gropius (October 5, 1916 – April 22, 1935) was the daughter of the architect Walter Gropius and the composer and diarist Alma Mahler and the
stepdaughter of the novelist and poet Franz Werfel. She is a "Randfigur" (peripheral person) whose importance lies in her key relationships to major figures: a
muse who inspired the composer Alban Berg as well as Werfel and the Nobel Prize-winning writer Elias Canetti. Manon Gropius is most often cited as the "angel"
and dedicatee of Berg's Violin Concerto (1935).
</item 92>

<item 93>
List of The Young and the Restless cast members
The Young and the Restless is an American television soap opera, created by William J. Bell and Lee Phillip Bell for CBS. It first aired on March 26, 1973. The
longest - running current cast member is Doug Davidson, who has portrayed private investigator Paul Williams since May 23, 1978. Jeanne Cooper, who portrayed
the soap opera's matriarch Katherine Chancellor, holds the record for the series' longest - running cast member, airing from November 1973 until her death in
May 2013. Melody Thomas Scott and Eric Braeden, who portray Nikki and Victor Newman, are the second and third longest - running cast members, having joined in
February 1979 and February 1980, respectively. Kate Linder has portrayed Esther Valentine since April 1982, and rounds out the series' top four longest -
running cast members. The following list is of cast members who are currently on the show: both main and recurring members, as well as those who are debuting,
departing or returning from the series.
</item 93>

<item 94>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 94>

<item 95>
Amy McKenzie
Amy McKenzie (born August 2, 1959 in Appleton, Wisconsin) is an American producer, director, and actress. She is one of the founders of the New Age Vaudeville
theatre company and the Third Avenue Playhouse.
</item 95>

<item 96>
Valley Girls
``Valley Girls ''provides insight on the mysterious past of character Lily van der Woodsen (played by Kelly Rutherford as an adult and Brittany Snow as a
teenager) through a series of flashbacks to her life as a teenager in the 1980s. In the past, Lily runs away from her wealthy parents to live in the San
Fernando Valley with her sister Carol Rhodes (Krysten Ritter), the black sheep of the family. In the present, Lily's daughter Serena van der Woodsen (Blake
Lively) rebels against her mother while her classmates prepare for the Prom. The episode introduces the main cast of Valley Girls as guest actors.
</item 96>

<item 97>
Snapper Foster
Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless. An original character since the show's inception, the role was
played by William Gray Espy from March 26, 1973 to July 1975, and David Hasselhoff from 1975 to May 1982. Espy briefly reprised the character from February 28,
2003 to March 5, 2003, and Hasselhoff briefly reprised the role from June 15 -- 21, 2010.
</item 97>

<item 98>
Diana Bracho
Diana Bracho is the daughter of actor/director Julio Bracho, the niece of actress Andrea Palma and the aunt of actor Julio Bracho (named after his grandfather).
She married Dr. Felipe Bracho, a university professor. They have a daughter, Andrea. She married, secondly, to Rafael Cortes, an artist, designer and painter.
He died in March 2011.
</item 98>

<item 99>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 99>

<item 100>
Damian Wayne
Having grown up in a laboratory, Damian Wayne as a pre-adolescent is left by his mother in the care of his father, who had been unaware of his son's existence.
He is violent and self - important and was trained by the League of Assassins, learning to kill at a young age, which troubles the relationship with his father,
who refuses to kill. However, the Dark Knight does care for his lost progeny. After the events of Batman R.I.P. and Batman: Battle for the Cowl, he takes the
role of Robin at ten years of age, becoming the fifth person to use the Robin persona. He first worked with Dick Grayson before going to work alongside his
father, upon the original's return to the role of Batman. He continued to serve as Robin until 2013's Batman, Inc. # 8, in which he is killed by the Heretic, an
agent of his mother and his own artificially - aged clone. In 2014's Batman and Robin vol. 2, # 37, Batman resurrects Damian Wayne.
</item 100>
=== END ITEM id=5c3ec20381be59cd ===
