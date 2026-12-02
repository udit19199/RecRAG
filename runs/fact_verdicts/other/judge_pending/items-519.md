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

=== ITEM id=fec61ef38e84961d ===
Gold sentences and facts:
Sentence 0: Kylo Ren is a fictional character in the Star Wars franchise . Introduced in the 2015 film Star Wars : The Force Awakens , he is portrayed by Adam Driver . Kylo Ren is the chosen name of Ben Solo , the son of original Star Wars trilogy characters Han Solo and Leia Organa . Though trained by his uncle Luke Skywalker as a Jedi , he has been seduced to the dark side of the Force by Supreme Leader Snoke and aspires to be as powerful as his grandfather , Darth Vader . Kylo Ren is also the master of the Knights of Ren , as well as a commander and later the supreme leader of the First Order , an organization spawned from the fallen Galactic Empire . He is featured in The Force Awakens media and merchandising and appears in the film 's sequel , Star Wars : The Last Jedi ( 2017 ) .
  Fact 0.0: Kylo Ren is a fictional character in the Star Wars franchise.
  Fact 0.1: Kylo Ren was introduced in the 2015 film Star Wars: The Force Awakens.
  Fact 0.2: Kylo Ren is portrayed by Adam Driver.
  Fact 0.3: Kylo Ren is the chosen name of Ben Solo.
  Fact 0.4: Ben Solo is the son of original Star Wars trilogy characters Han Solo and Leia Organa.
  Fact 0.5: Kylo Ren was trained by his uncle Luke Skywalker as a Jedi.
  Fact 0.6: Kylo Ren has been seduced to the dark side of the Force by Supreme Leader Snoke.
  Fact 0.7: Kylo Ren aspires to be as powerful as his grandfather, Darth Vader.
  Fact 0.8: Kylo Ren is the master of the Knights of Ren.
  Fact 0.9: Kylo Ren is a commander of the First Order.
  Fact 0.10: Kylo Ren later became the supreme leader of the First Order.
  Fact 0.11: The First Order is an organization spawned from the fallen Galactic Empire.
  Fact 0.12: Kylo Ren is featured in The Force Awakens media and merchandising.
  Fact 0.13: Kylo Ren appears in the film's sequel, Star Wars: The Last Jedi.
  Fact 0.14: Star Wars: The Last Jedi was released in 2017.
Sentence 1: Abrams told Empire in August 2015 , `` Kylo Ren is not a Sith . He works under Supreme Leader Snoke , who is a powerful figure on the Dark Side of the Force . '' Abrams had previously told Entertainment Weekly that the character , `` came to the name Kylo Ren when he joined a group called the Knights of Ren . '' Robbie Collin of The Telegraph described Ren as `` a hot - headed , radicalised Dark Side jihadi , whose red lightsaber splutters and crackles as violently as his temper '' . Abrams noted , `` The lightsaber is something that he built himself , and is as dangerous and as fierce and as ragged as the character . '' The Telegraph also explains that Ren 's wild and erratic temper and `` angsty '' instability make him dangerous . Melissa Leon of The Daily Beast describes Ren 's use of the Force as `` formidable '' , citing his ability to stop a blaster shot mid-air , immobilize victims and probe their minds against their will .
  Fact 1.0: Abrams told Empire in August 2015 that Kylo Ren is not a Sith.
  Fact 1.1: Abrams told Empire in August 2015 that Kylo Ren works under Supreme Leader Snoke.
  Fact 1.2: Abrams told Empire in August 2015 that Supreme Leader Snoke is a powerful figure on the Dark Side of the Force.
  Fact 1.3: Abrams had previously told Entertainment Weekly that the character came to the name Kylo Ren when he joined a group called the Knights of Ren.
  Fact 1.4: Robbie Collin of The Telegraph described Ren as a hot-headed, radicalised Dark Side jihadi.
  Fact 1.5: Robbie Collin of The Telegraph described Ren's red lightsaber as spluttering and crackling as violently as his temper.
  Fact 1.6: Abrams noted that the lightsaber is something Ren built himself.
  Fact 1.7: Abrams noted that the lightsaber is as dangerous, fierce and ragged as the character.
  Fact 1.8: The Telegraph explains that Ren's wild and erratic temper and angsty instability make him dangerous.
  Fact 1.9: Melissa Leon of The Daily Beast describes Ren's use of the Force as formidable.
  Fact 1.10: Melissa Leon cites Ren's ability to stop a blaster shot mid-air.
  Fact 1.11: Melissa Leon cites Ren's ability to immobilize victims.
  Fact 1.12: Melissa Leon cites Ren's ability to probe victims' minds against their will.

Retrieved items:
<item 1>
Kylo Ren’s arc recalls Jacen Solo, while his design resembles Revan. Abrams says Ren is not a Sith but serves the powerful Dark Side figure Supreme Leader
Snoke; he took his name after joining the Knights of Ren. Critics describe him as radicalized, hot-tempered, and unstable. His self-built red lightsaber is
ragged, crackling, and dangerous—reflecting his fierce, volatile nature.
</item 1>

<item 2>
Kylo Ren
Ren soon learns that the pilot had entrusted his astromech droid , BB - 8 , with the map . Poe flees with the help of rogue stormtrooper Finn , who later finds
BB - 8 , and the scavenger Rey . Finn , Rey , and BB - 8 escape Jakku in the Millennium Falcon , and are soon intercepted by the ship 's former owner , Han Solo
, and his co-pilot Chewbacca . It is revealed that Ren is the son of Han and Leia , and was once one of Luke 's Jedi pupils . He was drawn to the dark side of
the Force by the First Order 's Supreme Leader Snoke . He then helped to destroy his uncle Luke 's new Jedi Academy . However , Ren still feels the pull of the
light side of the Force and seeks the strength to overcome this weakness from his grandfather Darth Vader , whose burnt helmet is in Ren 's possession .
Arriving at the Maz Kanata castle , Ren captures Rey , who he senses has seen the map . While interrogating her with the Force , he realizes that she is strong
with the Force herself , though unaware of it .
</item 2>

<item 3>
Kylo Ren was developed for The Force Awakens by J.J. Abrams and Michael Arndt, without George Lucas’s direct involvement. Abrams said the First Order was
inspired by ODESSA, a theoretical network of SS officers who fled to Argentina after World War II. Adam Driver’s casting was announced in April 2014; Ren
debuted anonymously in the November teaser wielding a jagged, crossguard red lightsaber. His name was revealed in December, and Driver’s role confirmed in May
</item 3>

<item 4>
Kylo Ren, also known as Ben Solo, is a Star Wars character who first appeared in *The Force Awakens* (2015). He was created by Lawrence Kasdan and J.J. Abrams.
The film received coverage and awards recognition, and Kylo was voted the seventh-greatest movie villain in 2018. StarWars.com and Wookieepedia provide further
information.
</item 4>

<item 5>
Kylo Ren
Kylo Ren - wikipedia Kylo Ren Jump to : navigation , search `` Kylo '' redirects here . For the web browser , see Kylo ( web browser ) . Kylo Ren Ben Solo Star
Wars character Kylo Ren 's costume displayed on a mannequin First appearance The Force Awakens ( 2015 ) Created by Lawrence Kasdan J.J.
</item 5>

<item 6>
Kylo Ren appears as a viewpoint character in Alan Dean Foster’s 2015 *The Force Awakens* novelization and is mentioned in *Aftermath: Empire’s End* and
*Phasma*. *Empire’s End* says Ben Solo was born on Chandrila the day the Empire remnants and New Galactic Republic signed a peace treaty. Critics praised Adam
Driver’s performance, Ren’s conflicted depth and costume, and his potential for future stories. Peter Bradshaw called him cruel, spite
</item 6>

<item 7>
Kylo Ren is portrayed as a formidable Force user who can stop blaster shots, immobilize people, and probe minds. Creators describe him as emotionally driven,
reckless, and less fully formed than Darth Vader—not a conventional villain. Critics found his Vader-like design derivative, but Adam Driver’s performance gave
him haunting complexity. His vulnerable, human face underscores a character torn between the Dark and Light sides.
</item 7>

<item 8>
Kylo Ren
Jump up ^ Travers , Peter ( December 16 , 2015 ) . `` Star Wars : The Force Awakens '' . Rolling Stone . Retrieved December 21 , 2015 . Jump up ^ Buchanan ,
Kyle ( November 11 , 2015 ) . `` Let 's Discuss the Ending of Star Wars : The Force Awakens '' . Vulture.com . Retrieved December 19 , 2015 . Jump up ^ Cohen ,
David S. ( June 23 , 2016 ) . `` The Force Awakens Rings Up Eight Saturn Awards '' . Variety . Retrieved June 23 , 2016 . Jump up ^ Agar , Chris ( January 22 ,
2018 ) . `` Kylo Ren Voted Seventh - Greatest Movie Villain '' . Screen Rant . Retrieved January 24 , 2018 . External links ( edit ) Wikimedia Commons has media
related to Kylo Ren . Kylo Ren in the StarWars.com Databank Kylo Ren on Wookieepedia ,
</item 8>

<item 9>
Kylo Ren
Ren 's character arc shares similarities with that of the Star Wars expanded universe character Jacen Solo , the son of Han Solo and Princess Leia who threatens
the galaxy as a fallen Jedi . Additionally , critics have noted a resemblance between Ren 's character design and that of Revan , the protagonist of Knights of
the Old Republic . Character ( edit ) Abrams told Empire in August 2015 , `` Kylo Ren is not a Sith . He works under Supreme Leader Snoke , who is a powerful
figure on the Dark Side of the Force . '' Abrams had previously told Entertainment Weekly that the character , `` came to the name Kylo Ren when he joined a
group called the Knights of Ren . '' Robbie Collin of The Telegraph described Ren as `` a hot - headed , radicalised Dark Side jihadi , whose red lightsaber
splutters and crackles as violently as his temper '' . Abrams noted , `` The lightsaber is something that he built himself , and is as dangerous and as fierce
and as ragged as the character . '' The Telegraph also explains that Ren 's wild and erratic temper and `` angsty '' instability make him dangerous .
</item 9>

<item 10>
Kylo Ren, born Ben Solo, is Han and Leia’s son and Luke’s former Jedi pupil. Turned by Snoke, he joins the First Order and seeks to emulate Darth Vader, yet
remains conflicted and emotionally volatile. In *The Force Awakens*, he kills Han, fights Rey, and is separated from her as Starkiller Base collapses. In *The
Last Jedi*, he kills Snoke, becomes Supreme Leader, and attacks the Resistance; Luke’s Force projection enables their escape.
</item 10>

<item 11>
Kylo Ren
Abrams and Michael Arndt , with no direct participation from Star Wars creator George Lucas . According to director Abrams , the First Order is inspired by
ODESSA , a theoretical network of SS officers who fled to Argentina following World War II . Driver 's casting in the film in an unnamed role was first
announced on April 29 , 2014 . Kylo Ren was first seen , but still not named , in the 88 - second The Force Awakens teaser trailer released by Lucasfilm on
November 28 , 2014 , wielding a jagged red lightsaber with a crossguard . The name Kylo Ren was revealed by Entertainment Weekly in a Lucasfilm - designed Topps
- style trading card mockup in December 2014 . A May 2015 Vanity Fair photo shoot by Annie Leibovitz confirmed that Driver would be portraying Kylo . In an
interview with Time , The Force Awakens costume designer Michael Kaplan said that Abrams requested that Ren 's mask be designed to be memorable for a child .
After numerous attempts to gain Abrams ' approval , the final design was selected .
</item 11>

<item 12>
Kylo Ren, portrayed by Adam Driver, is the chosen name of Ben Solo, son of Han Solo and Leia Organa and nephew of Luke Skywalker. Trained as a Jedi by Luke, he
turns to the dark side under Supreme Leader Snoke, seeking to emulate his grandfather, Darth Vader. Master of the Knights of Ren and First Order commander, he
later becomes its Supreme Leader. He is introduced in *The Force Awakens* (2015) and appears in *The Last Jedi*
</item 12>

<item 13>
Kylo Ren
Though trained by his uncle Luke Skywalker as a Jedi , he has been seduced to the dark side of the Force by Supreme Leader Snoke and aspires to be as powerful
as his grandfather , Darth Vader . Kylo Ren is also the master of the Knights of Ren , as well as a commander and later the supreme leader of the First Order ,
an organization spawned from the fallen Galactic Empire . He is featured in The Force Awakens media and merchandising and appears in the film 's sequel , Star
Wars : The Last Jedi ( 2017 ) . Contents ( hide ) 1 Concept and creation 2 Character 3 Appearances 3.1 Feature films 3.1. 1 The Force Awakens ( 2015 ) 3.1. 2
The Last Jedi ( 2017 ) 3.2 Related works and promotional material 3.3 Novels 4 Reception 5 Family tree 6 References 7 External links Concept and creation ( edit
) After Lucasfilm was acquired by The Walt Disney Company in 2012 , the script for The Force Awakens was written by Lawrence Kasdan , J.J.
</item 13>

<item 14>
Kylo Ren
Novels ( edit ) Kylo Ren is a point of view character in the 2015 novelization of The Force Awakens by Alan Dean Foster . In the 2017 Chuck Wendig novel Star
Wars : Aftermath : Empire 's End , Ben Solo is stated as having been born on the planet Chandrila on the same day as a peace treaty is signed between the
remnants of the Empire and the New Galactic Republic . Kylo Ren is additionally mentioned in the 2017 novel Star Wars : Phasma . Reception ( edit ) Adam Driver
received positive reviews for his performance as Kylo Ren . Both the character of Kylo Ren and Driver 's performance have been positively received . Many
complimented Ren 's conflicted nature and depth , as well as his costume design , and noted there were many places the character could be taken in future
installments . Peter Bradshaw of The Guardian praised the character and the actor alike , saying , `` He is gorgeously cruel , spiteful and capricious -- and
unlike the Vader of old , he is given to petulant temper tantrums , with his lightsaber drawn . ''
</item 14>

<item 15>
The Wikipedia page for Kylo Ren (revision 822171546) categorizes him as a Star Wars extraterrestrial supervillain and fictional character introduced in 2015.
Listed traits include commander, dictator, henchman, kidnapper, mass murderer, patricide, telekinetic, telepath, torturer, and interrogator. The page was last
edited January 24, 2018.
</item 15>

<item 16>
Kylo Ren
You normally think of order , and structure , and full commitment and no hesitation ... he 's just a little bit more unpolished . It 's in his costume , in his
lightsaber -- how you kind of get the sense that it could just not work at any moment ; that it could just blow up . That 's kind of like a big metaphor for him
. Appearances ( edit ) Model of Kylo 's cross-bladed lightsaber on display at Star Wars Launch Bay at Disney 's Hollywood Studios ( 2015 ) . Feature films (
edit ) The Force Awakens ( 2015 ) ( edit ) Main article : Star Wars : The Force Awakens Kylo Ren first appears in The Force Awakens as the commander of the
First Order , a sinister regime that has risen from the remains of the old Galactic Empire . After arriving at Jakku to retrieve a map containing the
coordinates for the location of Luke Skywalker , Ren kills an old vicar known as Lor San Tekka and captures Resistance pilot Poe Dameron , who has also been
sent to recover the map by General Leia Organa .
</item 16>

<item 17>
Kylo Ren
Ren engages Luke in battle and appears to blow him up and cut him in half , but Luke remains standing ; `` Luke '' is revealed to be simply a vision projected
from the real Luke on Ahch - To , serving as a distraction which allows the Resistance to escape from the First Order . When Luke vanishes , the First Order
storms the base , but Resistance has already evacuated ; he shares a final look with Rey through the Force before Rey closes the door to the Millennium Falcon
and escapes with the Resistance . Related works and promotional material ( edit ) He is a playable character in the 2015 Force Awakens add - on to the Disney
Infinity 3.0 video game , with an Infinity character figurine available separately . He is also a character in the strategy video game Star Wars : Force Arena .
Hasbro has released a 3 ⁄ - inch ( 9.5 cm ) Kylo Ren action figure , and a 6 - inch ( 15 cm ) figure in their Black Series line .
</item 17>

<item 18>
Kylo Ren
Abrams Michael Arndt Portrayed by Adam Driver Voiced by Adam Driver ( Disney Infinity 3.0 , Lego Star Wars : The Force Awakens , Lego Star Wars : The Resistance
Rises ) Matthew Wood ( Star Wars Battlefront II ) Roger Craig Smith ( Star Wars Battlefront II ) Information Full name Ben Solo Species Human Gender Male
Occupation Supreme Leader of the First Order Master of the Knights of Ren Former Jedi Padawan Affiliation First Order Knights of Ren New Jedi Order ( formerly )
Family Han Solo ( father ) Leia Organa ( mother ) Relatives Luke Skywalker ( maternal uncle ) Anakin Skywalker ( maternal grandfather ) Padmé Amidala ( maternal
grandmother ) Bail Organa ( adopted maternal grandfather ) Breha Organa ( adopted maternal grandmother ) Shmi Skywalker ( maternal great - grandmother )
Homeworld Chandrila Kylo Ren is a fictional character in the Star Wars franchise . Introduced in the 2015 film Star Wars : The Force Awakens , he is portrayed
by Adam Driver . Kylo Ren is the chosen name of Ben Solo , the son of original Star Wars trilogy characters Han Solo and Leia Organa .
</item 18>

<item 19>
Kylo Ren
Before the duel is finished , they are separated by a seismic fissure created by the collapsing base . Rey and the others escape as Snoke orders General Hux to
evacuate the base and bring Ren to him to complete his training . The last Jedi ( 2017 ) ( edit ) Main article : Star Wars : The Last Jedi Ren 's inner conflict
continues into The Last Jedi , specifically through his conversations with Rey , with whom he connects through the Force . Rey believes that his conflict will
ultimately bring him back to the light side . Ren captures her and brings her before Snoke , who orders Ren to kill her . However , Ren uses the Force to ignite
a lightsaber at Snoke 's side and cut him in half , killing him . Ren beseeches Rey to join him in creating a new order , separate from the legacies created by
Snoke and Luke . When Rey refuses , Ren declares himself Supreme Leader of the First Order , and orders his forces to attack the Resistance base on Crait .
</item 19>

<item 20>
Kylo Ren, Han and Leia’s son and a former Jedi pupil of Luke, serves the First Order after turning to the dark side under Snoke, yet struggles with the pull of
the light. Rey, Finn, and BB-8 escape Jakku and join Han and Chewbacca. Ren captures Rey but discovers her Force potential; she escapes using a mind trick. At
Starkiller Base, Han urges Ren—Ben—to return to the light, but Ren kills him. After Finn is wounded
</item 20>
=== END ITEM id=fec61ef38e84961d ===

=== ITEM id=32fc963f31bf167c ===
Gold sentences and facts:
Sentence 0: David Michael Draiman (born March 13, 1973) is an American songwriter and the vocalist for the band Disturbed as well as for the band Device.
  Fact 0.0: David Michael Draiman was born on March 13, 1973.
  Fact 0.1: David Michael Draiman is an American songwriter.
  Fact 0.2: David Michael Draiman is the vocalist for the band Disturbed.
  Fact 0.3: David Michael Draiman is the vocalist for the band Device.
Sentence 1: Terry Alan Kath (January 31, 1946 – January 23, 1978) was an American musician and songwriter, best known as the original guitarist, one of the lead singers and founding members of the rock band Chicago.
  Fact 1.0: Terry Alan Kath lived January 31, 1946 to January 23, 1978.
  Fact 1.1: Terry Alan Kath was an American musician.
  Fact 1.2: Terry Alan Kath was an American songwriter.
  Fact 1.3: Terry Alan Kath was best known as the original guitarist of the rock band Chicago.
  Fact 1.4: Terry Alan Kath was one of the lead singers of the rock band Chicago.
  Fact 1.5: Terry Alan Kath was a founding member of the rock band Chicago.

Retrieved items:
<item 1>
Circus Diablo
Circus Diablo is an American rock band, formed in early 2006 by Billy Morrison (vocals), Billy Duffy (lead guitar) and Ricky Warwick (rhythm guitar).

 Fuel frontman Brett Scallions and Velvet Revolver drummer Matt Sorum subsequently joined the band on bass and drums, respectively.

 To date, Circus Diablo have released one studio album, entitled "Circus Diablo".
</item 1>

<item 2>
David M. Arden
David M. Arden (born September 6, 1949) is an American concert pianist whose performing and recording career has focused predominantly on contemporary and
American classical repertoire, including premiere performances and first recordings of piano works by a number of notable contemporary composers, such as Henryk
Górecki, Luciano Berio, Earle Brown, Carson Kievman and David Lang.

 The Russian composer Galina Ustvolskaya named Arden's recording of her 12 Preludes for Piano as her preferred recording of that work.
</item 2>

<item 3>
Assembly of Dust
Assembly of Dust (also known as AOD) is an American rock band formed in 2002 by former Strangefolk frontman Reid Genauer.

 After the breakup of Strangefolk, Genauer decided to record a solo album, and he recruited some friends from Strangefolk's days on the road to help out.

 After titling the 2003 solo release “Assembly of Dust,” Genauer decided to use the name for his new group.

 AOD originally featured Genauer on lead vocals and guitar, Nate Wilson on the keyboard, Adam Terrell on lead guitar, John Leccese on bass, and Andy Herrick on
drums.

 In recent years the band has experienced some transformations, and the current status of the band now features Reid Genauer on lead vocals and guitar, Adam
Terrell on lead guitar, John Leccese on bass, Jason Crosby on the keys and violin, and Dave Diamond on the drums.

 Despite the changes in the band's lineup, AOD has managed to maintain the same high energy and tight musical finesse for which they are known.
</item 3>

<item 4>
Matt Thiessen
Matthew Arnold "Matt" Thiessen (born August 12, 1980) is a Canadian-American musician, singer and songwriter known for being co-founder, lead singer, guitarist,
pianist, and primary songwriter for the Christian rock band Relient K.

 With Relient K, he has released eight full-length albums, including three that were certified Gold, and three that peaked in the top twenty on the "Billboard"
200.

 Outside of his work with Relient K, Thiessen maintains a low-profile side project called Matthew Thiessen and the Earthquakes.

 In 2009, he co-produced and collaborated on Owl City's album "Ocean Eyes".
</item 4>

<item 5>
Rock &amp; Roll Over Tour
It is the first Kiss song in which Ace sings lead vocals.

 This was the first tour on which "Beth" was performed live; instead of being played by the entire band, it was sung solo by drummer Peter Criss to a recording
of the instrumental track from the Destroyer album.
</item 5>

<item 6>
Warrel Dane
Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.

 He is also known as the former lead singer of currently inactive progressive metal band Nevermore.

 He is a natural baritone, though he was known for his high-pitched vocals with Serpent's Knight and on the first two Sanctuary albums.

 Later in his career, Dane became more notable for his distinctively deep, dramatic voice.
</item 6>

<item 7>
Terry Kath
Terry Alan Kath (January 31, 1946 – January 23, 1978) was an American musician and songwriter, best known as the original guitarist, one of the lead singers and
founding members of the rock band Chicago.

 He has been praised by the band for his guitar skills and Ray Charles-influenced vocal style.
</item 7>

<item 8>
Device (metal band)
Device was an industrial metal band started by David Draiman, frontman of the heavy metal group Disturbed.

 Draiman was approached by Geno Lenardo, former guitarist of Filter, and together they started to work on new material.

 The two started work on a debut album in June 2012.

 The result of those sessions, "Device", was released on April 9, 2013.

 The first single and third track, "Vilify" was released to radio ahead of the album on February 19, 2013, alongside its first music video, directed by P. R.
Brown.

 The second single and the introductory track, "You Think You Know", was released on June 11, 2013, alongside its music video, directed once again by Brown.
</item 8>

<item 9>
Wishing You Were Here
"Wishing You Were Here" is a song written by Peter Cetera for the group Chicago and recorded for their album "Chicago VII" (1974), with lead vocals by Terry
Kath (uncredited on the original album package), while Cetera sang the song's bridge.

 The third single released from that album, it reached #11 on the U.S. "Billboard" Hot 100, #9 on the "Cash Box" Top 100, and hit #1 on the Easy Listening
chart.
</item 9>

<item 10>
Ted Kooshian
Ted Kooshian (born October 8, 1961) is an American jazz pianist, keyboardist, and composer, who has performed with Aretha Franklin, Chuck Berry, Marvin
Hamlisch, Sarah Brightman, Il Divo, and Blood, Sweat, and Tears.

 Kooshian has played in many Broadway pit orchestras, and has been a member of the Ed Palermo Big Band since 1994.

 Originally from San Jose, California, Kooshian has been performing since the 1980s.
</item 10>

<item 11>
Katherine Dienes
Katherine Dienes (born 1970) is a New Zealand-born organist, conductor and composer.

 She is currently Organist and Master of the Choristers at Guildford Cathedral and is the first woman to hold the most senior musical post in a Church of
England cathedral.

 Her husband is Patrick Williams - librarian of the Royal Phillharmonic Orchestra, and they have a daughter, Hannah, who is currently a chorister at Guildford
Cathedral
</item 11>

<item 12>
Pantera
Pantera was an American heavy metal band from Arlington, Texas.

 The group was formed in 1981 by the Abbott brothers – drummer Vinnie Paul and guitarist Dimebag Darrell – along with lead vocalist Terry Glaze.

 Bassist Rex Brown joined the band the following year, replacing Tommy D. Bradford, who was the unofficial original.

 Having started as a glam metal band, Pantera released four albums during the 1980s.

 Looking for a new and heavier sound, Pantera replaced Glaze with Phil Anselmo in late 1986 and released "Power Metal" in 1988.

 With its fifth album, 1990's "Cowboys from Hell", Pantera introduced a groove metal sound.

 Pantera's sixth album, 1992's "Vulgar Display of Power", exhibited an even heavier sound. "

Far Beyond Driven" (1994) debuted at number one on the "Billboard" 200.
</item 12>

<item 13>
Karlfried Graf Dürckheim
Karl Friedrich Alfred Heinrich Ferdinand Maria Graf Eckbrecht von Dürckheim-Montmartin (24 October 1896 – 28 December 1988) was a German diplomat,
psychotherapist and Zen Master.

 A veteran of World War I, he was introduced to Zen Buddhism early in life.

 After obtaining a doctorate in psychology, he became an avid supporter of the Nazi Party.

 Following World War II he was imprisoned in Japan which transformed him spiritually.

 Upon returning to Germany he became a leading proponent of the Western esoteric spiritual tradition, synthesizing teachings from Christian Mysticism, Depth
Psychology and Zen Buddhism.
</item 13>

<item 14>
Tom Johnston (musician)
Charles Thomas "Tom" Johnston (born August 15, 1948) is an American musician.

 He is a guitarist and vocalist, known principally as a founder, guitarist, lead vocalist and songwriter for the rock group The Doobie Brothers, as well as for
his own solo career.

 His off-and-on career with The Doobie Brothers spans more than 40 years, during which time the band exhibited numerous successful styles.
</item 14>

<item 15>
Jason White (musician)
Jason White (born November 11, 1973) is an American musician, best known as the current touring guitarist for the American punk rock band Green Day.

 He has played as a touring member of Green Day since 1999.

 However, in 2012, he was promoted to being an official member of the band before demoting himself back to his touring guitarist role in 2016.

 He is also the guitarist/vocalist for the Californian punk band Pinhead Gunpowder, lead guitarist/lead vocalist for California, and co-founder of Adeline
Records alongside Billie Joe Armstrong.
</item 15>

<item 16>
Daron Malakian
Daron Vartan Malakian (Armenian: Տարօն/Տարոն Վարդան Մալաքեան, born July 18, 1975) is an Armenian–American singer-songwriter, multi-instrumentalist, and record
producer.

 He is best known as the guitarist, songwriter and second vocalist of the rock band System of a Down and as the lead vocalist, lead guitarist and songwriter of
the band Scars on Broadway.

 Like the rest of the Hollywood-based band System of a Down, he is of Armenian ancestry, but he is the only member to have been born in the United States.

 Daron Malakian is known for his distinctive playing and is ranked 40th in Loudwire's list of "Top 50 Hard Rock + Metal Guitarists Of All Time" and #11 in
MusicRadar's poll, "The 20 Greatest Metal Guitarists Ever".

 He is placed 30th in Guitar World's List of The 100 Greatest Heavy Metal Guitarists of All Time.
</item 16>

<item 17>
David Draiman
David Michael Draiman (born March 13, 1973) is an American songwriter and the vocalist for the band Disturbed as well as for the band Device.

 Draiman is known for his distorted voice and percussive singing style.

 In November 2006, Draiman was voted number 42 on the "Hit Parader"’s ""Top 100 Metal Vocalists of All Time"".

 Draiman has written some of Disturbed's most successful singles, such as "Stupify", "Down with the Sickness", "Indestructible", and "Inside the Fire".
</item 17>

<item 18>
Terry Glaze
Terrence Lee Glaze (born November 29, 1964, Columbus), known as Terry Lee, is a Texas-raised singer and guitarist who is most known for his work in American
heavy metal bands Lord Tracy and Pantera.
</item 18>

<item 19>
Peter Wichers
Peter Wichers is best known as one of the founding members of Swedish melodic death metal band, Soilwork.

 From 1995 until late 2005, when he announced his departure from the band, he was known as the lead guitarist and also a songwriter, especially on their
"Stabbing the Drama" album., He rejoined Soilwork in 2008 and played on 2010s The Panic Broadcast and in June 2012 he quit Soilwork for the second time.

 After leaving Soilwork, he filled in for Adam Dutkiewicz when he was injured on Killswitch Engage's European tour.

 More recently, he has collaborated with singers from across the melodic death metal genre including Anders Fridén, former band mate Björn "Speed" Strid and
John Bush (vocalist of Anthrax) to make a CD much in the same style as "Roadrunner United", entitled "Nuclear Blast All-Stars".

 He also co-wrote Warrel Dane's solo record "Praises to the War Machine".
</item 19>

<item 20>
Cosmic Dust (band)
Cosmic Dust, also known as the Cosmic Dust Fusion Band, is an instrumental jazz band formed in 1990 by Jim Templeton.

 The band was the first well-known group that guitarist Myles Kennedy played in.

 The original lineup consisted of Jim Templeton on keyboard, Gary Edighoffer on saxophone, Clipper Anderson on double bass, Myles Kennedy on guitar, and Scott
Reusser on drums.

 Kennedy eventually left the band and went on to become the lead vocalist/lead guitarist for a jazz fusion group called Citizen Swing and later an alternative
rock band called The Mayfield Four.

 Kennedy is now fronting and playing guitar for the hard rock/alternative metal band Alter Bridge, which he helped form with Creed members Mark Tremonti, Scott
Phillips, and Brian Marshall in 2004, and is also the lead vocalist for Slash's solo band on tour.
</item 20>
=== END ITEM id=32fc963f31bf167c ===

=== ITEM id=bf7e0ed809bb8def ===
Gold sentences and facts:
Sentence 0: The 2018 Winter Olympics , officially known as the XXIII Olympic Winter Games ( French : Les XXIIIèmes Jeux olympiques d'hiver ; Hangul : 제 23 회 동계 올림픽 ; RR : Je - isipsamhoe Donggye Ollimpik ) and commonly known as PyeongChang 2018 ( ( phjʌŋ. tɕhaŋ ) ) , is a major international multi-sport event scheduled to take place from 9 to 25 February 2018 in Pyeongchang County , South Korea .
  Fact 0.0: The 2018 Winter Olympics are officially known as the XXIII Olympic Winter Games.
  Fact 0.1: The French name of the 2018 Winter Olympics is Les XXIIIemes Jeux olympiques d'hiver.
  Fact 0.2: The Hangul name of the 2018 Winter Olympics is 제 23 회 동계 올림픽.
  Fact 0.3: The Revised Romanization name of the 2018 Winter Olympics is Je - isipsamhoe Donggye Ollimpik.
  Fact 0.4: The 2018 Winter Olympics are commonly known as PyeongChang 2018.
  Fact 0.5: The 2018 Winter Olympics is a major international multi-sport event.
  Fact 0.6: The 2018 Winter Olympics is scheduled to take place from 9 to 25 February 2018.
  Fact 0.7: The 2018 Winter Olympics is scheduled to take place in Pyeongchang County, South Korea.
Sentence 1: XXIII Olympic Winter Games Host city Pyeongchang , South Korea Motto Passion . Connected . Korean : 하나 된 열정 . ( Hanadoen Yeoljeong ) Nations participating 90 ( estimated ) Events 102 in 7 sports ( 15 disciplines ) Opening ceremony 9 February ( 31 days from now ) Closing ceremony 25 February Stadium Pyeongchang Olympic Stadium Winter < Sochi 2014 Beijing 2022 > Summer < Rio de Janeiro 2016 Tokyo 2020 >
  Fact 1.0: The XXIII Olympic Winter Games have host city Pyeongchang, South Korea.
  Fact 1.1: The motto of the XXIII Olympic Winter Games is Passion. Connected.
  Fact 1.2: The Korean motto of the XXIII Olympic Winter Games is 하나 된 열정 (Hanadoen Yeoljeong).
  Fact 1.3: An estimated 90 nations are participating in the XXIII Olympic Winter Games.
  Fact 1.4: The XXIII Olympic Winter Games have 102 events in 7 sports with 15 disciplines.
  Fact 1.5: The opening ceremony of the XXIII Olympic Winter Games is on 9 February.
  Fact 1.6: The page states the opening ceremony of the XXIII Olympic Winter Games is 31 days from now.
  Fact 1.7: The closing ceremony of the XXIII Olympic Winter Games is on 25 February.
  Fact 1.8: The stadium of the XXIII Olympic Winter Games is Pyeongchang Olympic Stadium.
  Fact 1.9: The navigation box lists Sochi 2014 and Beijing 2022 as Winter Games.
  Fact 1.10: The navigation box lists Rio de Janeiro 2016 and Tokyo 2020 as Summer Games.

Retrieved items:
<item 1>
2018 Winter Olympics
Moritz 1952 Oslo 1956 Cortina d'Ampezzo 1960 Squaw Valley 1964 Innsbruck 1968 Grenoble 1972 Sapporo 1976 Innsbruck 1980 Lake Placid 1984 Sarajevo 1988 Calgary
1992 Albertville 1994 Lillehammer 1998 Nagano 2002 Salt Lake City 2006 Turin 2010 Vancouver 2014 Sochi 2018 Pyeongchang 2022 Beijing 2026 TBD 2030 TBD Ancient
Olympic Games Intercalated Games 1906 Paralympic Games Youth Olympic Games Events at the 2018 Winter Olympics ( PyeongChang , South Korea ) Alpine skiing
Biathlon Bobsleigh Cross-country skiing Curling Figure skating Freestyle skiing Ice hockey men women Luge Nordic combined Short track speed skating Skeleton Ski
jumping Snowboarding Speed skating Nations at the 2018 Winter Olympics in Pyeongchang , South Korea Africa Eritrea Kenya Madagascar Morocco South Africa Togo
Americas Argentina Bermuda Bolivia Brazil Canada Chile Colombia Dominica Ecuador Mexico Peru Puerto Rico United States Asia China Hong Kong India Iran Japan
Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia
</item 1>

<item 2>
2018 Winter Olympics
Louis 1908 London 1912 Stockholm 1916 Berlin 1920 Antwerp 1924 Paris 1928 Amsterdam 1932 Los Angeles 1936 Berlin 1940 Tokyo 1944 London 1948 London 1952
Helsinki 1956 Melbourne 1960 Rome 1964 Tokyo 1968 Mexico City 1972 Munich 1976 Montreal 1980 Moscow 1984 Los Angeles 1988 Seoul 1992 Barcelona 1996 Atlanta 2000
Sydney 2004 Athens 2008 Beijing 2012 London 2016 Rio de Janeiro 2020 Tokyo 2024 Paris 2028 Los Angeles 2032 TBD Winter Games 1924 Chamonix 1928 St. Moritz 1932
Lake Placid 1936 Garmisch - Partenkirchen 1940 Sapporo 1944 Cortina d'Ampezzo 1948 St.
</item 2>

<item 3>
2018 Winter Olympics
Pyeongchang Olympic Stadium -- opening and closing ceremonies Alpensia Ski Jumping Centre -- ski jumping , Nordic combined , snowboarding ( big air ) Alpensia
Biathlon Centre -- biathlon Alpensia Cross-Country Centre -- cross-country skiing , Nordic combined Alpensia Sliding Centre -- luge , bobsleigh , and skeleton
Olympic Village Yongpyong Alpine Centre -- alpine skiing ( slalom , giant slalom ) Stand - alone venues ( edit ) Bokwang Snow Park -- freestyle skiing and
snowboard Jeongseon Alpine Centre -- alpine skiing ( downhill , super-G , and combined ) Gangneung ( coastal cluster ) ( edit ) The coastal cluster is located
in the city of Gangneung .
</item 3>

<item 4>
2018 Winter Olympics
officially known as the XXIII Olympic Winter Games ( French : Les XXIIIèmes Jeux olympiques d'hiver ; Hangul : 제 23 회 동계 올림픽 ; RR : Je - isipsamhoe Donggye
Ollimpik ) and commonly known as PyeongChang 2018 ( ( phjʌŋ. tɕhaŋ ) ) , is a major international multi-sport event scheduled to take place from 9 to 25
February 2018 in Pyeongchang County , South Korea . The elected host city was announced on 6 July 2011 by the International Olympic Committee ( IOC ) after the
123rd IOC Session in Durban , South Africa . Pyeongchang won its bid on the first round of voting , receiving more votes than both Munich , Germany and Annecy ,
France combined . These will be South Korea 's second Olympic Games and its first Winter Games ; Seoul hosted the Summer Games in 1988 .
</item 4>

<item 5>
2018 Winter Olympics
Pyeongchang will be the third Asian city to host the Winter Games ; the first two were in Japan , at Sapporo ( 1972 ) and Nagano ( 1998 ) . Contents ( hide ) 1
Bidding 1.1 Host city election 2 Tickets 3 Preparations 3.1 Torch relay 4 Venues 4.1 Pyeongchang ( Mountain cluster ) 4.1. 1 Alpensia Sports Park 4.1. 2 Stand -
alone venues 4.2 Gangneung ( Coastal cluster ) 5 Sports 6 Participating National Olympic Committees 7 Calendar 8 Marketing 8.1 Branding 8.2 Mascots 9
Broadcasting rights 10 Concerns and controversies 10.1 Security 10.2 Jeongseon Alpine Centre Ecological Issues 10.3 Russian doping 10.3. 1 Official sanctions
10.3. 2 Reaction in Russia 10.3.
</item 5>

<item 6>
2018 Winter Olympics
The first tasks of the organizing committee were putting together a master plan for the games as well as forming a design for the venues . The IOC Coordination
Commission for the 2018 Winter Olympics made their first visit to Pyeongchang in March 2012 . By then , construction was already underway on the Olympic Village
. In June 2012 , construction began on a high - speed rail line that will connect Pyeongchang to Seoul . Olympic venues 2018 The International Paralympic
Committee met for an orientation with the Pyeongchang 2018 organizing committee in July 2012 . Then - IOC President Jacques Rogge visited Pyeongchang for the
first time in February 2013 . On 27 June 2014 the Pyeongchang Olympic Committee announced their mascot selection contest . The contest ran from 15 September
2014 to 30 September 2014 . The 2013 Special Olympics World Winter Games were held in Pyeongchang .
</item 6>

<item 7>
2018 Winter Olympics
Connected . Korean : 하나 된 열정 . ( Hanadoen Yeoljeong ) Nations participating 90 ( estimated ) Events 102 in 7 sports ( 15 disciplines ) Opening ceremony 9
February ( 31 days from now ) Closing ceremony 25 February Stadium Pyeongchang Olympic Stadium Winter < Sochi 2014 Beijing 2022 > Summer < Rio de Janeiro 2016
Tokyo 2020 > Pyeongchang Location in South Korea Pyeongchang Winter Olympics Hangul 평창 동계 올림픽 Hanja 平 昌 冬季 올림픽 Revised Romanization Pyeongchang Donggye Ollimpik
McCune -- Reischauer P'yŏngch'ang Tonggye Ollimp'ik Part of a series on 2018 Winter Olympics ( show ) Bid process ( bid details ) Venues Torch relay Mascots
Broadcasters Opening ceremony ( flag bearers ) Chronological summary Medal table ( medalists ) World and Olympic records Concerns and controversies Closing
ceremony ( flag bearers ) Paralympics IOC KOC POCOG The 2018 Winter Olympics ,
</item 7>

<item 8>
2018 Winter Olympics
North Korean athletes will be allowed to cross the DMZ into South Korea since two North Korean figure skaters qualified . North Korea agreed in negotiations
with South Korea to send the qualified athletes for the Winter Olympics . Russia 's status remained unclear due to the state - sponsored doping scandal . On 5
December 2017 it was announced that the Russian Olympic Committee was suspended effective immediately . Individual athletes who qualified and can demonstrate
they have complied with the IOC 's doping regulations will be allowed to compete as `` Olympic Athletes from Russia , '' ( OAR ) under a neutral flag and with
the Olympic anthem played in any ceremony . ( hide ) Participating National Olympic Committees Albania Andorra Argentina Armenia Australia Austria Azerbaijan
Belarus Belgium Bermuda Bolivia Bosnia and Herzegovina Brazil Bulgaria Canada Chile China Colombia Croatia Cyprus Czech Republic Denmark Dominica Ecuador
Eritrea Estonia Finland France Georgia Germany Great Britain Greece Hong Kong Hungary Iceland India Iran Ireland Israel Italy Japan Kazakhstan Kenya Kosovo
Kyrgyzstan Latvia Lebanon Liechtenstein Lithuania Luxembourg Macedonia Madagascar Malaysia Malta Mexico Moldova Monaco Mongolia Montenegro Morocco Netherlands
New Zealand North Korea Norway Olympic Athletes from Russia Pakistan Peru Philippines Poland Portugal Puerto Rico Romania San Marino Serbia Singapore Slovakia
Slovenia South Africa South Korea ( host ) Spain Sweden
</item 8>

<item 9>
1924 Winter Olympics medal table
Partly due to this , varying figures are reported for the number of participants . The International Olympic Committee ( IOC ) website suggests that 258
athletes from 16 nations participated in 16 events across 9 sports . In contrast , the Sports - Reference website lists 313 participants from 19 countries .
Bill Mallon , a prominent Olympic Games historian , quotes a figure of 291 competitors in his Historical Dictionary of the Olympic Movement . Meanwhile the
official report for the 1924 Summer and Winter Olympics listed 293 athletes from 17 nations . Finland placed second on the table , collecting four gold medals
amongst a total of eleven . Clas Thunberg won five of their medals , achieving a medal in each of the speed skating events he took part in ; collecting three
gold medals , one silver and one bronze . Eight of the competing nations achieved at least one gold medal , with only Belgium and the hosts , France , medalling
without winning a gold medal . One medal was reallocated in 1974 ; during the games , Thorleif Haug of Norway had been awarded the bronze medal in ski jumping ,
along with his three gold medals .
</item 9>

<item 10>
Beijing
Cancelled due to World War II Summer Paralympic Games host cities 1960 : Rome 1964 : Tokyo 1968 : Tel Aviv 1972 : Heidelberg 1976 : Toronto 1980 : Arnhem 1984 :
New York City / Stoke Mandeville 1988 : Seoul 1992 : Barcelona / Madrid 1996 : Atlanta 2000 : Sydney 2004 : Athens 2008 : Beijing 2012 : London 2016 : Rio de
Janeiro 2020 : Tokyo 2024 : Paris 2028 : Los Angeles Winter Olympic Games host cities 1924 : Chamonix 1928 : St. Moritz 1932 : Lake Placid 1936 : Garmisch -
Partenkirchen 1940 : Cancelled due to World War II 1944 : Cancelled due to World War II 1948 : St. Moritz 1952 : Oslo 1956 : Cortina d'Ampezzo 1960 : Squaw
Valley 1964 : Innsbruck 1968 : Grenoble 1972 : Sapporo 1976 : Innsbruck 1980 : Lake Placid
</item 10>

<item 11>
2018 Winter Olympics
The Gangneung Olympic Park will include the following four venues : Gangneung Hockey Centre -- ice hockey ( men competition ) Gangneung Curling Centre --
curling Gangneung Oval -- speed skating Gangneung Ice Arena -- short track speed skating and figure skating In addition , a stand - alone venue is located on
the grounds of Catholic Kwandong University : Kwandong Hockey Centre -- ice hockey ( women competition ) Sports ( edit ) The 2018 Winter Olympics will feature
102 events in 15 sports . Four new disciplines in existing sports will be introduced in Pyeongchang , including big air snowboarding , mixed doubles curling ,
mass start speed skating , and mixed team alpine skiing . For the first time since 1998 , the National Hockey League will not provide accommodations ( including
a break in the season for all teams during the Olympics ) to allow its players to participate in the men 's ice hockey tournament . The NHL 's decision stemmed
from their demands that the IOC cover the cost of insuring the NHL players who participate in the Games .
</item 11>

<item 12>
2018 Winter Olympics
Poland Portugal Puerto Rico Romania San Marino Serbia Singapore Slovakia Slovenia South Africa South Korea ( host ) Spain Sweden Switzerland Chinese Taipei
Thailand Timor - Leste Togo Turkey Ukraine United States Uzbekistan Calendar ( edit ) All dates are KST ( UTC + 9 ) OC Opening ceremony Event competitions Event
finals EG Exhibition gala CC Closing ceremony February 8th Thu 9th Fri 10th Sat 11th Sun 12th Mon 13th Tue 14th Wed 15th Thu 16th Fri 17th Sat 18th Sun 19th Mon
20th Tue 21st Wed 22nd Thu 23rd Fri 24th Sat 25th Sun Events Ceremonies OC CC N / A Alpine skiing 11 Biathlon 11 Bobsleigh Cross country skiing 12 Curling
Figure skating EG 5 Freestyle skiing 10 Ice hockey Luge Nordic combined Short track speed skating 8 Skeleton Ski jumping Snowboarding 10 Speed skating 14 Total
events 5 7 8 8 6 7 5 9 6 5 7 8 6 8 102 Cumulative total 5 12 20 28 34 41 46 55
</item 12>

<item 13>
2018 Winter Olympics
The New York Times . Retrieved 9 January 2018 . Jump up ^ `` With one year until 2018 Winter Games , Russia 's status murky '' . 9 February 2017 . Jump up ^ ``
IOC suspends Russian NOC and creates a path for clean individual athletes to compete in Pyeongchang 2018 under the Olympic flag '' . IOC. 5 December 2017 .
Retrieved 5 December 2017 . Jump up ^ `` Quota allocation for Alpine skiing '' . www.data.fis-ski.com/ . International Ski Federation ( FIS ) . 8 August 2017 .
Retrieved 8 August 2017 . Jump up ^ `` 2018 Winter Olympics '' . IIHF . iihf.com . Retrieved 18 May 2015 . Jump up ^ `` Quota allocation for Cross-country
skiing '' . www.data.fis-ski.com/ . International Ski Federation ( FIS ) . 8 August 2017 . Retrieved 8 August 2017 . Jump up ^ `` Pyeongchang 2018 Winter
Olympics '' .
</item 13>

<item 14>
1924 Winter Olympics medal table
1924 Winter Olympics medal table - wikipedia 1924 Winter Olympics medal table Jump to : navigation , search Publicity poster for the event The 1924 Winter
Olympics , officially known as the I Olympic Winter Games , and known at the time as Semaine Internationale des Sports d'Hiver ( `` International Winter Sports
Week '' ) , was a winter multi-sport event held in Chamonix , France , from 25 January to 5 February 1924 . Norway topped the table , collecting seventeen
medals in total , including four gold , three of which were won by Thorleif Haug in the nordic combined and cross-country skiing events . Norway also achieved
two podium sweeps , winning all three medals in both the 50 km cross-country skiing and the nordic combined . This remained a record at the Winter Olympics
until 2014 . When it was held , the games were not formally recognised as being the Olympics , but acknowledged that they were held under the `` high patronage
of the International Olympic Committee '' . Partly due to this , varying figures are reported for the number of participants .
</item 14>

<item 15>
2018 Winter Olympics
Mexico Peru Puerto Rico United States Asia China Hong Kong India Iran Japan Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia North Korea Pakistan Philippines
Singapore South Korea Chinese Taipei Thailand Timor - Leste Uzbekistan Europe Albania Andorra Armenia Austria Azerbaijan Belarus Belgium Bosnia and Herzegovina
Bulgaria Croatia Cyprus Czech Republic Denmark Estonia Finland France Georgia Germany Great Britain Greece Hungary Iceland Ireland Israel Italy Kosovo Latvia
Liechtenstein Lithuania Luxembourg Macedonia Malta Moldova Monaco Montenegro Netherlands Norway Poland Portugal Romania San Marino Serbia Slovakia Slovenia
Spain Sweden Switzerland Turkey Ukraine Oceania Australia New Zealand Other Olympic Athletes from Russia Venues of the 2018 Winter Olympics Pyeongchang Mountain
Cluster Alpensia Biathlon Centre Cross-Country Centre Ski Jumping Centre Convention Centre IBC Alpensia Sliding Centre Yongpyong Alpine Centre Pyeongchang
Olympic Stadium Pyeongchang Olympic Village Bokwang Phoenix Park Stand - alone venues : Jeongseon Alpine Centre Phoenix Snow Park Gangneung Coastal Cluster
Gangneung Olympic Park Gangneung Curling Centre Gangneung Hockey Centre Gangneung Ice Arena Gangneung Oval Kwandong Hockey Centre Gangneung Olympic Village
Italics indicate non-competition venues .
</item 15>

<item 16>
2018 Winter Olympics
The 2013 Special Olympics World Winter Games were held in Pyeongchang . The Pyeongchang Organizing Committee for the 2018 Olympic & Paralympic Winter Games
created Pyeongchang WINNERS in 2014 by recruiting university students living in South Korea to spread awareness of the Olympic Games through social networking
services and news articles . Torch relay ( edit ) Main article : 2018 Winter Olympics torch relay Venues ( edit ) Main article : Venues of the 2018 Winter
Olympics and Paralympics Dragon Valley Ski Resort Pyeongchang ( mountain cluster ) ( edit ) Alpensia sports park ( edit ) The Alpensia Resort in Daegwallyeong -
myeon will be the focus of the 2018 Pyeongchang Winter Olympics .
</item 16>

<item 17>
2018 Winter Olympics
1 Official sanctions 10.3. 2 Reaction in Russia 10.3. 3 Criticism 11 See also 12 Notes and references 13 External links Bidding ( edit ) Main article : Bids for
the 2018 Winter Olympics Pyeongchang bid to host both the 2010 and 2014 Winter Olympic Games but lost in the final rounds of voting by three and four votes
respectively . Pyeongchang won its bid for the 2018 Winter Olympic Games in the first round of voting , receiving 63 of the 95 votes cast , giving it the
majority required to be elected host city . Munich also launched a bid to host these Games . Prior to Beijing 's successful 2022 Winter Olympics bid , Munich
would have become the first city to host both the Winter and the Summer Games , having previously hosted the 1972 Summer Olympics , but received 25 votes .
Annecy ( in southeastern France ) launched a bid , but failed to secure public support from local citizens . Their bid received seven votes .
</item 17>

<item 18>
2018 Winter Olympics
Numbers in parentheses indicate the number of medal events contested in each sports discipline . Alpine skiing ( 11 ) ( details ) Biathlon ( 11 ) ( details )
Bobsleigh ( 3 ) ( details ) Cross-country skiing ( 12 ) ( details ) Curling ( 3 ) ( details ) Figure skating ( 5 ) ( details ) Freestyle skiing ( 10 ) ( details
) Ice hockey ( 2 ) ( details ) Luge ( 4 ) ( details ) Nordic combined ( 3 ) ( details ) Short track speed skating ( 8 ) ( details ) Skeleton ( 2 ) ( details )
Ski jumping ( 4 ) ( details ) Snowboarding ( 10 ) ( details ) Speed skating ( 14 ) ( details ) Participating national Olympic committees ( edit ) A total of 90
teams have qualified at least one athlete so far ( 89 nations , and the delegation from Russia which will compete under the IOC flag ) . Ecuador , Eritrea ,
Kosovo , Malaysia , and Singapore are scheduled to make their Winter Olympics debut if they decide to participate .
</item 18>

<item 19>
Bermuda at the 2018 Winter Olympics
14 May 2017 . Retrieved 16 December 2017 . Nations at the 2018 Winter Olympics in Pyeongchang , South Korea Africa Eritrea Ghana Kenya Madagascar Morocco
Nigeria South Africa Togo Americas Argentina Bermuda Bolivia Brazil Canada Chile Colombia Ecuador Jamaica Mexico Puerto Rico United States Asia China East Timor
Hong Kong India Iran Japan Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia North Korea Pakistan Philippines Singapore South Korea Chinese Taipei Thailand
Uzbekistan Europe Albania Andorra Armenia Austria Azerbaijan Belarus Belgium Bosnia and Herzegovina Bulgaria Croatia Cyprus Czech Republic Denmark Estonia
Finland France Georgia Germany Great Britain Greece Hungary Iceland Ireland Israel Italy Kosovo Latvia Liechtenstein Lithuania Luxembourg Macedonia Malta
Moldova Monaco Montenegro Netherlands Norway Poland Portugal Romania San Marino Serbia Slovakia Slovenia Spain Sweden Switzerland Turkey Ukraine Oceania
Australia New Zealand Tonga Other Korea Olympic Athletes from Russia Bermuda at the Olympics Summer Olympic Games 1936 1948 1952 1956 1960 1964 1968 1972 1976
1980 1984 1992 2000 2008 2012 2016 Winter Olympic Games 1992 1994 1998 2002 2006 2014 2018 Bermuda did not participate in 1980 due to a boycott .
</item 19>

<item 20>
Beijing
: Sapporo 1976 : Innsbruck 1980 : Lake Placid 1984 : Sarajevo 1988 : Calgary 1992 : Albertville 1994 : Lillehammer 1998 : Nagano 2002 : Salt Lake City 2006 :
Turin 2010 : Vancouver 2014 : Sochi 2018 : Pyeongchang 2022 : Beijing 2026 : TBD 2030 : TBD Winter Paralympic Games host cities 1976 : Örnsköldsvik 1980 : Geilo
1984 : Innsbruck 1988 : Innsbruck 1992 : Albertville 1994 : Lillehammer 1998 : Nagano 2002 : Salt Lake City 2006 : Turin 2010 : Vancouver 2014 : Sochi 2018 :
PyeongChang 2022 : Beijing Host cities of Asian Games Summer 1951 : Delhi 1954 : Manila 1958 : Tokyo 1962 : Jakarta 1966 : Bangkok 1970 : Bangkok 1974 : Tehran
1978 : Bangkok 1982 : Delhi 1986 : Seoul
</item 20>
=== END ITEM id=bf7e0ed809bb8def ===

=== ITEM id=c3651aa78c3e0900 ===
Gold sentences and facts:
Sentence 0: Anaïs Nin (] ; born Angela Anaïs Juana Antolina Rosa Edelmira Nin y Culmell; February 21, 1903 – January 14, 1977) was an essayist and memoirist born to Cuban parents in France, where she was also raised.
  Fact 0.0: Anaïs Nin was born Angela Anaïs Juana Antolina Rosa Edelmira Nin y Culmell.
  Fact 0.1: Anaïs Nin was born on February 21, 1903.
  Fact 0.2: Anaïs Nin died on January 14, 1977.
  Fact 0.3: Anaïs Nin was an essayist.
  Fact 0.4: Anaïs Nin was a memoirist.
  Fact 0.5: Anaïs Nin was born to Cuban parents.
  Fact 0.6: Anaïs Nin was born in France.
  Fact 0.7: Anaïs Nin was raised in France.
Sentence 1: Odysseas Elytis (Greek: Οδυσσέας Ελύτης , ] , pen name of Odysseas Alepoudellis, Greek: Οδυσσέας Αλεπουδέλλης ; 2 November 1911 – 18 March 1996) was regarded as a major exponent of romantic modernism in Greece and the world.
  Fact 1.0: Odysseas Elytis is a pen name of Odysseas Alepoudellis.
  Fact 1.1: Odysseas Elytis's Greek name is Οδυσσέας Ελύτης.
  Fact 1.2: Odysseas Alepoudellis's Greek name is Οδυσσέας Αλεπουδέλλης.
  Fact 1.3: Odysseas Elytis was born on 2 November 1911.
  Fact 1.4: Odysseas Elytis died on 18 March 1996.
  Fact 1.5: Odysseas Elytis was regarded as a major exponent of romantic modernism in Greece.
  Fact 1.6: Odysseas Elytis was regarded as a major exponent of romantic modernism in the world.
Sentence 2:  In 1979 he was awarded the Nobel Prize in Literature.
  Fact 2.0: Odysseas Elytis was awarded the Nobel Prize in Literature in 1979.

Retrieved items:
<item 1>
List of female Nobel laureates
The Nobel Prizes are awarded annually by the Royal Swedish Academy of Sciences, the Swedish Academy, the Karolinska Institute, and the Norwegian Nobel Committee
to individuals who make outstanding contributions in the fields of Chemistry, Physics, Literature, Peace, Physiology or Medicine and Economics.

 All but the economics prize were established by the 1895 will of Alfred Nobel, which dictates that the awards should be administered by the Nobel Foundation.

 The Nobel prize in Economics, or The Sveriges Riksbank Prize in Economic Sciences in Memory of Alfred Nobel, was established in 1968 by the Sveriges Riksbank,
the central bank of Sweden, for outstanding contributions in the field of Economics.

 Each prize is awarded by a separate committee; the Royal Swedish Academy of Sciences awards the Prizes in Physics, Chemistry, and Economics, the Swedish
Academy awards the Prize in Literature, the Karolinska Institute awards the Prize in Physiology or Medicine, and the Norwegian Nobel Committee awards the Prize
in Peace.

 Each recipient receives a medal, a diploma and a cash prize that has varied throughout the years.
</item 1>

<item 2>
Albert Camus
Albert Camus (] ; 7 November 1913 – 4 January 1960) was a French philosopher, author, and journalist.

 His views contributed to the rise of the philosophy known as absurdism.

 He wrote in his essay "The Rebel" that his whole life was devoted to opposing the philosophy of nihilism while still delving deeply into individual freedom.

 He won the Nobel Prize in Literature in 1957.
</item 2>

<item 3>
Seduction of the Minotaur
Seduction of the Minotaur is an autobiographical novel by the mixed nationality writer Anaïs Nin, the last part of her "Cities of the Interior" sequence.

 It is about a woman named Lillian, and her self-psychoanalysis.

 The setting is taken from Anaïs' diary account of her first trip to Acapulco in 1947, and the novel repeats much of the first part of "The Diary of Anaïs Nin"
volume V.

 Since the author was concerned with psychology rather than physical adventure, there is actually less violence in the novel than in the diary account.

 The exception is that the doctor allows himself to be shot because he is loved only as a doctor and never as a man, perhaps patterned after her understanding
of Otto Rank's death.
</item 3>

<item 4>
Eugène Ionesco
Eugène Ionesco (born Eugen Ionescu, ] ; 26 November 1909 – 28 March 1994) was a Romanian-French playwright who wrote mostly in French, and one of the foremost
figures of the French Avant-garde theatre.

 Beyond ridiculing the most banal situations, Ionesco's plays depict the solitude and insignificance of human existence in a tangible way.
</item 4>

<item 5>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 5>

<item 6>
Fire: From a Journal of Love
Fire: From the Unexpurgated Diary of Anaïs Nin (full title "Fire: From A Journal of Love: the Unexpurgated Diary of Anaïs Nin (1934–1937)") is a 1995 book that
is based on material excerpted from the unpublished diaries of Anais Nin.

 It corresponds temporally to part of Anaïs Nin's published diaries, but consists mostly of material about her love life that was too sensitive or secret to
publish in her lifetime or in that of others involved.
</item 6>

<item 7>
Nearer the Moon
Nearer the Moon: From a Journal of Love (full title "Nearer the Moon: From a Journal of Love, the Unexpurgated Diary of Anaïs Nin (1937–1939)") is a 1996 book
based upon material excerpted from the unpublished diaries of Anaïs Nin.

 It corresponds temporally to part of Nin's published diaries.

 It consists mainly of material that was left out of the published version because it would have hurt people involved or their relationships with Anaïs Nin had
it been published at the time.
</item 7>

<item 8>
Alice Munro
Alice Ann Munro ( , "née" Laidlaw ; born 10 July 1931) is a Canadian short story writer and Nobel Prize winner.

 Munro's work has been described as having revolutionized the architecture of short stories, especially in its tendency to move forward and backward in time.

 Her stories have been said to "embed more than announce, reveal more than parade."
</item 8>

<item 9>
Naguib Mahfouz Medal for Literature
The Naguib Mahfouz Medal for Literature is a literary award for Arabic literature.

 It is given to the best contemporary novel written in Arabic, but not available in English translation.

 The winning book is then translated into English, and published by American University in Cairo Press.

 It was first awarded in 1996 and is presented annually on December 11, the birthday of Nobel laureate Naguib Mahfouz, by the President of the American
University in Cairo.
</item 9>

<item 10>
Naguib Mahfouz
Naguib Mahfouz (Arabic: نجيب محفوظ‎ ‎ "Nagīb Maḥfūẓ ", ] ; December 11, 1911 – August 30, 2006) was an Egyptian writer who won the 1988 Nobel Prize for
Literature.

 He is regarded as one of the first contemporary writers of Arabic literature, along with Tawfiq el-Hakim, to explore themes of existentialism.

 He published 34 novels, over 350 short stories, dozens of movie scripts, and five plays over a 70-year career.

 Many of his works have been made into Egyptian and foreign films.
</item 10>

<item 11>
Penelope Fitzgerald
Penelope Fitzgerald (17 December 1916 – 28 April 2000) was an English Booker Prize-winning novelist, poet, essayist and biographer.

 In 2008, "The Times" included her in a list of "the 50 greatest British writers since 1945".

 In 2012, "The Observer" named her final novel, "The Blue Flower" one of "the ten best historical novels".
</item 11>

<item 12>
The Diary of Anaïs Nin
The Diary of Anaïs Nin is the published version of Anaïs Nin's own private manuscript diary, which she began at age 11 in 1914 during a trip from Europe to New
York with her mother and two brothers.

 Anaïs Nin would later say she had begun the diary as a letter to her father, Cuban composer Joaquín Nin, who had abandoned the family a few years earlier.
</item 12>

<item 13>
Arabian Nights and Days
Arabian Nights and Days (1979) is a novel by Egyptian writer Naguib Mahfouz, winner of the Nobel Prize for Literature.

 The novel serves as a sequel and companion piece for "One Thousand and One Nights" and includes many of the same characters that appeared in the original work
such as Shahryar, Scheherazade, and Aladdin.
</item 13>

<item 14>
Anaïs Nin
Anaïs Nin (] ; born Angela Anaïs Juana Antolina Rosa Edelmira Nin y Culmell; February 21, 1903 – January 14, 1977) was an essayist and memoirist born to Cuban
parents in France, where she was also raised.

 She spent some time in Spain and Cuba, but lived most of her life in the United States, where she became an established author.

 She wrote journals (which span more than 60 years, beginning when she was 11 years old and ending shortly before her death), novels, critical studies, essays,
short stories, and erotica.

 A great deal of her work, including "Delta of Venus" and "Little Birds", was published posthumously.
</item 14>

<item 15>
Odysseas Elytis
Odysseas Elytis (Greek: Οδυσσέας Ελύτης , ] , pen name of Odysseas Alepoudellis, Greek: Οδυσσέας Αλεπουδέλλης ; 2 November 1911 – 18 March 1996) was regarded as
a major exponent of romantic modernism in Greece and the world.

 In 1979 he was awarded the Nobel Prize in Literature.
</item 15>

<item 16>
Incest: From a Journal of Love
Incest: From a Journal of Love: The Unexpurgated Diary of Anaïs Nin (1932–1934) is a 1992 non-fiction book by Anaïs Nin.

 It is a continuation of the diary entries first published in "Henry and June: From the Unexpurgated Diary of Anaïs Nin".

 It features Nin's relationships with writer Henry Miller, his wife June Miller, the psychoanalyst Otto Rank, her father Joaquín Nin, and her husband Hugh
Parker Guiler.

 She also copied some of her correspondence with these people into her diary.

 Much of this book was written in English, although those of her letters which were originally written in French and Spanish were translated.

 Most of this diary takes place in France, particularly Clichy, Paris and Louveciennes.
</item 16>

<item 17>
Henry and June
Henry and June: From the Unexpurgated Diary of Anaïs Nin (full title "Henry and June: From A Journal of Love: the Unexpurgated Diary of Anaïs Nin (1931–1932)")
is a 1986 book that is based upon material excerpted from the unpublished diaries of Anaïs Nin.
</item 17>

<item 18>
Nobel Prize in Literature
Since 1901, the Nobel Prize in Literature (Swedish: "Nobelpriset i litteratur" ) has been awarded annually to an author from any country who has, in the words
of the will of Alfred Nobel, produced "in the field of literature the most outstanding work in an ideal direction" (original Swedish: "den som inom litteraturen
har producerat det mest framstående verket i en idealisk riktning").

 Though individual works are sometimes cited as being particularly noteworthy, here "work" refers to an author's work as a whole.

 The Swedish Academy decides who, if anyone, will receive the prize in any given year.

 The academy announces the name of the chosen laureate in early October.

 It is one of the five Nobel Prizes established by the will of Alfred Nobel in 1895; the others are the Nobel Prize in Chemistry, Nobel Prize in Physics, Nobel
Peace Prize, and Nobel Prize in Physiology or Medicine.
</item 18>

<item 19>
Anaïs Nin: A Biography
Anaïs Nin: A Biography is Deirdre Bair's award-winning biography of writer Anaïs Nin.

 It is considered arguably by many to be the most comprehensive, well-researched, and scholarly biography available of Nin.

 Though the biography has received praise, it has also angered some fans of Anaïs Nin as well as some of her former associates, some of whom claim that Bair's
critical and rigorous investigation of Anaïs Nin's life is unsympathetic.
</item 19>

<item 20>
Collages (novel)
Collages, published in 1964, was Anaïs Nin's last published novel (excluding her erotica).

 It is very different from the previous novels of the "Cities of the Interior" series, because it contains none of the familiar characters in those novels.

 It is also different in that it takes place on two continents, has about two dozen important characters, and for the first time in Anaïs Nin's work the female
lead is not seeking psychological wholeness.

 Most of Anaïs Nin's other novels only have a few main characters, there is rarely much geographical movement in the other novels, and usually the lead
character is a woman seeking psychological wholeness.
</item 20>
=== END ITEM id=c3651aa78c3e0900 ===
