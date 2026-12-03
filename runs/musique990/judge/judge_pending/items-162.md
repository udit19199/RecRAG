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

This file has 3 items.

=== ITEM id=26d5bd8ccf9b9071 ===
Gold sentences and facts:
Sentence 0: Bound By the Beauty is a 1989 album by Jane Siberry. It received better reviews than her previous album, "The Walking", and the title track received more extensive radio airplay than Siberry had seen since "One More Colour" in 1985.
  Fact 0.0: Bound By the Beauty is a 1989 album by Jane Siberry.
  Fact 0.1: Bound By the Beauty received better reviews than her previous album, 'The Walking'.
  Fact 0.2: The title track of Bound By the Beauty received more extensive radio airplay than Siberry had seen since 'One More Colour' in 1985.
Sentence 1: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 1.0: Casa Loma (Spanish for 'Hill House') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 1.1: Casa Loma is now a historic house museum and landmark.
  Fact 1.2: Casa Loma was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt.
  Fact 1.3: The architect of Casa Loma was E. J. Lennox.
  Fact 1.4: E. J. Lennox designed several other city landmarks.
  Fact 1.5: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
Sentence 2: Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto who has worked with artists like Nelly Furtado, Tori Amos and Jane Siberry. Fusing acoustic and electronic elements, his work is identifiable for its signature "warm" piano sound and live strings mixed with filtered synthesizers and other electronic manipulations . Besides production, Bradley is a solo recording artist. His debut album 'Deep Freeze' was released on UMI Records in 2006.
  Fact 2.0: Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto.
  Fact 2.1: Gavin Bradley has worked with artists like Nelly Furtado, Tori Amos and Jane Siberry.
  Fact 2.2: Gavin Bradley's work fuses acoustic and electronic elements.
  Fact 2.3: Gavin Bradley's work is identifiable for its signature 'warm' piano sound.
  Fact 2.4: Gavin Bradley's work features live strings mixed with filtered synthesizers and other electronic manipulations.
  Fact 2.5: Besides production, Gavin Bradley is a solo recording artist.
  Fact 2.6: Gavin Bradley's debut album 'Deep Freeze' was released on UMI Records in 2006.

Retrieved items:
<item 1>
Château de Chalmazel
The Château de Chalmazel, or Château des Talaru is a castle situated in the "commune" of Chalmazel, in the Loire "département" of France. It is located in the
Haut-Forez, between the towns of Saint-Étienne and Thiers. Its name in medieval times was "Saint-Jehan-des-Neiges". The castle dominates the valley of the
Lignon and it was built to be an impregnable fortress on the instructions of the Count of Forez.
</item 1>

<item 2>
Bound by the Beauty
Bound By the Beauty is a 1989 album by Jane Siberry. It received better reviews than her previous album, "The Walking", and the title track received more
extensive radio airplay than Siberry had seen since "One More Colour" in 1985.
</item 2>

<item 3>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 3>

<item 4>
Fatal Bond
Fatal Bond is a 1991 Australian erotic thriller film, directed by Vince Monton, starring Linda Blair and Jerome Ehlers. It was filmed in the Northern Beaches
area of Sydney, Australia, including Narrabeen Caravan Park.
</item 4>

<item 5>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 5>

<item 6>
The Choice (2016 film)
Principal photography on the film began on October 13, 2014, in Wilmington, North Carolina, and lasted through November 21. For the first three days, the crew
and extras filmed at the Dockside Restaurant & Bar and Bridge Tender Marina along with actors, near Wrightsville Beach. On October 20, filming was taking place
at Hanover Seaside Club in Wrightsville Beach. The production later moved to downtown Wilmington, where filming took place in a house.
</item 6>

<item 7>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada Frank Welker
</item 7>

<item 8>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 8>

<item 9>
A Prisoner of Birth
A Prisoner of Birth is a mystery novel by English author Jeffrey Archer, first published on 6 March 2008 by Macmillan. This book is a contemporary retelling of
Dumas's "The Count of Monte Cristo". The novel saw Archer return to the first place in the fiction best-seller list for the first time in a decade.
</item 9>

<item 10>
By the Light of the Silvery Moon (song)
``By The Light of the Silvery Moon ''or`` By the Light of the Silv'ry Moon'' is a popular song. The music was written by Gus Edwards, and the lyrics by Edward
Madden. The song was published in 1909 and first performed on stage by Lillian Lorraine in the Ziegfeld Follies of 1909. It was one of a series of moon -
related Tin Pan Alley songs of the era. The song was also used in the short - lived Broadway show Miss Innocence (September 27 - October 9, 1909) when it was
sung by Frances Farr.
</item 10>

<item 11>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 11>

<item 12>
Beauty and the Beast (2017 film)
In Rococo - era France, an enchantress disguised as a beggar arrives at a ball and offers the host, a coldhearted prince, a rose for shelter. When he refuses,
she transforms him into a beast and his servants into household objects, and erases the castle from the memories of their loved ones. She casts a spell on the
rose and warns the prince that the curse will never lift unless he learns to love another, and earn their love in return, before the last petal falls.
</item 12>

<item 13>
Landesmuseum Württemberg
The museum's main location is the Old Castle in Stuttgart. The nearby granary and the cellar of the New Castle also contain parts of the collections as well as
Waldenbuch Castle outside of Stuttgart.
</item 13>

<item 14>
Mechtilde of the Blessed Sacrament
Mechtilde of the Blessed Sacrament (birth name Catherine de Bar, 31 December 1614 – 6 April 1698), was born at Saint-Dié, Lorraine in northeastern France.
</item 14>

<item 15>
List of Disney's Beauty and the Beast characters
The Featherduster is a maid of the castle, who is also Lumière's girlfriend. She is transformed into a feather duster as a cause of the Enchantress' spell. She
appears in Beauty and the Beast and Belle's Magical World. She also makes a cameo in Beauty and the Beast: The Enchanted Christmas. There have been some changes
to her name throughout the different shows produced; in the musical, she is called Babette; and in Belle's Magical World, she is called Fifi. In the 2017 live -
action film, she is portrayed by Gugu Mbatha - Raw and is called Plumette and was transformed into a swan - shaped feather duster.
</item 15>

<item 16>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada
</item 16>

<item 17>
Buckingham Palace
At the centre of this wing is the famous balcony with the Centre Room behind its glass doors. This is a Chinese-style saloon enhanced by Queen Mary, who,
working with the designer Sir Charles Allom, created a more "binding" Chinese theme in the late 1920s, although the lacquer doors were brought from Brighton in
1873. Running the length of the piano nobile of the east wing is the great gallery, modestly known as the Principal Corridor, which runs the length of the
eastern side of the quadrangle. It has mirrored doors, and mirrored cross walls reflecting porcelain pagodas and other oriental furniture from Brighton. The
Chinese Luncheon Room and Yellow Drawing Room are situated at each end of this gallery, with the Centre Room obviously placed in the centre.
</item 17>

<item 18>
The Sound of Music
The Sound of Music opened on Broadway at the Lunt - Fontanne Theatre on November 16, 1959, moved to the Mark Hellinger Theatre on November 6, 1962, and closed
on June 15, 1963, after 1,443 performances. The director was Vincent J. Donehue, and the choreographer was Joe Layton. The original cast included Mary Martin
(at age 46) as Maria, Theodore Bikel as Captain Georg von Trapp, Patricia Neway as Mother Abbess, Kurt Kasznar as Max Detweiler, Marion Marlowe as Elsa
Schräder, Brian Davies as Rolf and Lauri Peters as Liesl. Sopranos Patricia Brooks and June Card were ensemble members in the original production. The show tied
for the Tony Award for Best Musical with Fiorello!. Other awards included Martin for Best Actress in a Musical, Neway for Best Featured Actress, Best Scenic
Design (Oliver Smith) and Best Conductor And Musical Director (Frederick Dvonch). Bikel and Kasznar were nominated for acting awards, and Donehue was nominated
for his direction.
</item 18>

<item 19>
Jacqueline MacInnes Wood
Jacqueline MacInnes Wood (born 17 April 1987) is a Canadian actress, disc jockey, singer and television host. She portrayed Olivia Castle in the film Final
Destination 5 and Steffy Forrester in TV soap opera The Bold and the Beautiful, the latter earning her three Daytime Emmy Award nominations in 2012, 2013 and
2018.
</item 19>

<item 20>
Westminster Abbey
Since the coronations in 1066 of both King Harold and William the Conqueror, coronations of English and British monarchs were held in the abbey. In 1216, Henry
III was unable to be crowned in London when he first came to the throne, because the French prince Louis had taken control of the city, and so the king was
crowned in Gloucester Cathedral. This coronation was deemed by the Pope to be improper, and a further coronation was held in the abbey on 17 May 1220. The
Archbishop of Canterbury is the traditional cleric in the coronation ceremony.[citation needed]
</item 20>

<item 21>
Bride of Frankenstein
Bride of Frankenstein Original US pressbook cover Directed by James Whale Produced by Carl Laemmle Jr. Screenplay by William Hurlbut Story by Adaptation:
William Hurlbut John L. Balderston Based on Premise suggested by Frankenstein by Mary Wollstonecraft Shelley Starring Boris Karloff Elsa Lanchester Colin Clive
Music by Franz Waxman Cinematography John J. Mescall Edited by Ted J. Kent Production company Universal Pictures Distributed by Universal Pictures Release date
April 19, 1935 (1935 - 04 - 19) (Chicago) April 20, 1935 (1935 - 04 - 20) (United States) Running time 75 minutes Country United States Language English Budget
$397,000 Box office $2 million
</item 21>

<item 22>
Excalibur
In Arthurian romance, a number of explanations are given for Arthur's possession of Excalibur. In Robert de Boron's Merlin, the first tale to mention the
``sword in the stone ''motif, Arthur obtained the British throne by pulling a sword from an anvil sitting atop a stone that appeared in a churchyard on
Christmas Eve. In this account, the act could not be performed except by`` the true king,'' meaning the divinely appointed king or true heir of Uther Pendragon.
This sword is thought by many to be the famous Excalibur, and its identity is made explicit in the later Prose Merlin, part of the Lancelot - Grail cycle. This
version also appears in the 1938 Arthurian novel The Sword in the Stone by British author T.H. White, and the Disney adaptation. They both quote the line from
Thomas Malory in the 15th century; ``Whoso Pulleth Out This Sword of this Stone and Anvil, is Rightwise King Born of all England ''. The challenge of drawing a
sword from a stone also appears in the Arthurian legends of Galahad, whose achievement of the task indicates that he is destined to find the Holy Grail,
</item 22>

<item 23>
The Goblin Emperor
The Goblin Emperor is a 2014 fantasy novel written by the American author Sarah Monette under the pseudonym Katherine Addison. The novel received the Locus
Award for Best Fantasy Novel and was nominated for the Nebula, Hugo and World Fantasy Awards. It was well received by critics, who noted the strength of the
protagonist's characterization and, unusual for fantasy, the work's warm and understated tone.
</item 23>

<item 24>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 24>

<item 25>
Beauty and the Beast (2017 film)
In Rococo - era France, an enchantress disguised as an old beggar woman arrives at a castle during a ball and offers the host, a coldhearted prince, a rose for
shelter. When he refuses, she transforms him into a beast and his servants into household objects, and erases the castle from the memories of their loved ones.
She casts a spell on the rose and warns the prince that the curse will never lift unless he learns to love another, and earn their love in return, before the
last petal falls.
</item 25>

<item 26>
Nicholas Carriger Estate
The Nicholas Carriger Estate (16-acre) is a collection of buildings located in Sonoma, California, United States. The estate consists of three buildings: the
main house built in 1847, a small house, which is a replica of the main house, built in 1860, and a winery, built in 1875. The main house and the Little
Carriger house fall in the architectural Greek revival style. There also is a locally quarried "candy rock" stone small building next to the main house that may
have been used as an ice house. The everflowing Yulupa Spring, which supplied water to the houses and is still flowing, is a short walk along a hillside pathway
from the main house. In 1979 the estate was designated a California Historical Landmark, and in 2001, it was added to the National Register of Historic Places.
</item 26>

<item 27>
Prince Prigio
Prince Prigio is a literary and comic fairy tale written by Andrew Lang in 1889, and illustrated by Gordon Browne. It draws in Lang's folklorist background for
many tropes.
</item 27>

<item 28>
Bluebeard's Castle
Bluebeard's Castle (; literally: "The Blue-Bearded Duke's Castle") is a one-act expressionist opera by Hungarian composer Béla Bartók. The libretto was written
by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by Charles Perrault. The
opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard (), and his new wife Judith (); the two have just eloped and
Judith is coming home to Bluebeard's castle for the first time.
</item 28>

<item 29>
Bondary
Bondary is a village in the administrative district of Gmina Michałowo, within Białystok County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Belarus. It lies approximately south-east of Michałowo and south-east of the regional capital Białystok.
</item 29>

<item 30>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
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
Sky Mirror
Sky Mirror is a public sculpture by artist Anish Kapoor. Commissioned by the Nottingham Playhouse, it is installed outside the theatre in Wellington Circus,
Nottingham, England. "Sky Mirror" is a -wide concave dish of polished stainless steel weighing and angled up towards the sky. Its surface reflects the
ever-changing environment.
</item 32>

<item 33>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 33>

<item 34>
Pidhirtsi Castle
Pidhirtsi Castle (; ) is a residential castle-fortress located in the village of Pidhirtsi in Lviv Oblast (province) western Ukraine, located eighty kilometers
east of Lviv. It was constructed by Guillaume Le Vasseur de Beauplan between 1635–1640 by order of the Polish-Lithuanian Commonwealth's Grand Crown Hetman
Stanisław Koniecpolski, on the place of the older fortress. The castle was then part of the Kingdom of Poland and it is regarded as the most valuable of
palace-garden complexes in the eastern borderlands (Kresy Wschodnie) of the former Polish-Lithuanian Commonwealth.
</item 34>

<item 35>
Fonthill (house)
Fonthill, also known as Fonthill Castle, was the home of the American archeologist and tile maker Henry Chapman Mercer, in Doylestown, Pennsylvania.
</item 35>

<item 36>
Krimulda Castle
The Krimulda Castle () is located just outside Sigulda, Sigulda municipality, Latvia and is a tourist attraction. The castle dates from the 14th century and was
destroyed in a war in 1601.
</item 36>

<item 37>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 37>

<item 38>
Gowran Castle
Gowran Castle is located in the centre of Gowran, County Kilkenny, Ireland. The castle is a manor house and was fully restored between 2013 and 2014.
</item 38>

<item 39>
Westminster Abbey
King Edward's Chair (or St Edward's Chair), the throne on which English and British sovereigns have been seated at the moment of coronation, is housed within
the abbey and has been used at every coronation since 1308. From 1301 to 1996 (except for a short time in 1950 when it was temporarily stolen by Scottish
nationalists), the chair also housed the Stone of Scone upon which the kings of Scots are crowned. Although the Stone is now kept in Scotland, in Edinburgh
Castle, at future coronations it is intended that the Stone will be returned to St Edward's Chair for use during the coronation ceremony.[citation needed]
</item 39>

<item 40>
The Kingdom of the Fairies
The Kingdom of the Fairies (), initially released in the United States as Fairyland, or the Kingdom of the Fairies and in Great Britain as The Wonders of the
Deep, or Kingdom of the Fairies, is a 1903 French silent film directed by Georges Méliès.
</item 40>

<item 41>
Pitch Perfect 3
The Bellas are left in disgrace after the incident with no hopes of winning the competition until Stacie calls the girls to inform she has given birth to a baby
girl and named her Bella. This motivates the Bellas to just perform their hearts out without trying to win. Back at the USO competition, the Bellas perform
tremendously to adoring crowds through different performances, repairing their reputation and chances to win in the process. Fergus is accepted by Amy, who
believes he came to one of their performances to see her. He accidentally reveals that he has not seen her perform at all, while confessing that he is only
trying to acquire an offshore account Amy's mother set up which contains US $180 million. After Amy shuts out Fergus again, Chicago and Zeke escort her away
from her father, who swears revenge on her. Meanwhile, only Beca is asked personally by DJ Khaled to open for him, disregarding the other Bellas. Beca politely
declines the offer and leaves to her room. Later, the Bellas are taken away by a Frenchman in a dark grey van out onto a yacht in a nearby harbor.
</item 41>

<item 42>
Vyshnivets Palace
The Vyshnivets Palace () or the Wiśniowiecki Palace () is located in the urban-type settlement of Vyshnivets (near the city of Zbarazh) in Ternopil Oblast of
western Ukraine. Historically, it was the main seat of the Wiśniowiecki princely family which takes its name from this castle.
</item 42>

<item 43>
Jacqueline MacInnes Wood
Jacqueline MacInnes Wood (born 17 April 1987) is a Canadian actress, disc jockey, singer and television host. She is best known for portraying Olivia Castle in
Final Destination 5 and Steffy Forrester in The Bold and the Beautiful, the latter earning her two Daytime Emmy Award nominations in 2012 and 2013.
</item 43>

<item 44>
Buckingham Palace
Various owners leased it from royal landlords and the freehold was the subject of frenzied speculation during the 17th century. By then, the old village of Eye
Cross had long since fallen into decay, and the area was mostly wasteland. Needing money, James I sold off part of the Crown freehold but retained part of the
site on which he established a 4-acre (16,000 m2) mulberry garden for the production of silk. (This is at the northwest corner of today's palace.) Clement
Walker in Anarchia Anglicana (1649) refers to "new-erected sodoms and spintries at the Mulberry Garden at S. James's"; this suggests it may have been a place of
debauchery. Eventually, in the late 17th century, the freehold was inherited from the property tycoon Sir Hugh Audley by the great heiress Mary Davies.
</item 44>

<item 45>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 45>

<item 46>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 46>

<item 47>
Things I Know to Be True
Things I Know To Be True is a theatre production produced by State Theatre Company South Australia and Frantic Assembly, directed by Geordie Brookman and Scott
Graham. It was written by Andrew Bovell and features the music of Nils Frahm. The play is naturalistic but features a great use of non-naturalistic physical
movement to emphasise the emotional connection between the characters - following the story of the Price Family and their problems. The play is set in Adelaide,
Australia, which is where the play held its World Premiere in May 2016. It subsequently toured the United Kingdom twice.
</item 47>

<item 48>
Beauty of the World
Beauty of the World () is a 1927 silent Italian film directed by Mario Almirante. The film features an early onscreen performance from Vittorio De Sica.
</item 48>

<item 49>
Katzenstein Castle
Katzenstein Castle is one of the oldest remaining Hohenstaufen castles in Germany. It is located in a borough that shares its name with the castle in the
Dischingen municipality of the Heidenheim district of Baden-Württemberg. The castle is open to visitors and contains several dining rooms as well as hotel
rooms.
</item 49>

<item 50>
Castle on the Hill
``Castle on the Hill ''Single by Ed Sheeran from the album ÷ Released 6 January 2017 (2017 - 01 - 06) Format Digital download Recorded 2016 Genre Folk - pop pop
rock Length 4: 21 Label Asylum Atlantic Songwriter (s) Ed Sheeran Benjamin Levin Producer (s) Ed Sheeran Benny Blanco Ed Sheeran singles chronology`` Lay It All
on Me'' (2015) ``Castle on the Hill ''(2017)`` Shape of You'' (2017) ``Lay It All on Me ''(2015)`` Castle on the Hill'' (2017) ``Shape of You ''(2017) Music
video`` Castle on the Hill'' on YouTube
</item 50>
=== END ITEM id=26d5bd8ccf9b9071 ===

=== ITEM id=bf84b0cf1bb557dc ===
Gold sentences and facts:
Sentence 0: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 0.0: Orlando furioso RV 819 is a three-act opera.
  Fact 0.1: Orlando furioso RV 819 was staged at Teatro San Angelo in Venice in 1714.
  Fact 0.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 0.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728) of 1727.
  Fact 0.4: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 0.5: Ristori's Orlando furioso was very successfully staged by Vivaldi and his father's 'impresa' in 1713.
  Fact 0.6: The music of Ristori's Orlando furioso survives in a few fragments retained in the score of RV 819.
  Fact 0.7: Peter Ryom, Vivaldi's first cataloguer, did not assign Orlando furioso RV 819 an RV number.
  Fact 0.8: Peter Ryom catalogued Orlando furioso RV 819 as RV Anh. 84.
  Fact 0.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.
Sentence 1: Antonio Vivaldi wrote at least three settings of the hymn Gloria in excelsis Deo, whose words date probably from the 4th Century and which is an integral part of the Ordinary of the Mass. Two survive: RV 588 and RV 589. A third, RV 590, is mentioned only in the Kreuzherren catalogue and presumed lost. The RV 589 Gloria is a familiar and popular piece among sacred works by Vivaldi. It was probably written at about the same time as the RV 588, possibly in 1715.
  Fact 1.0: Antonio Vivaldi wrote at least three settings of the hymn Gloria in excelsis Deo.
  Fact 1.1: The words of the Gloria in excelsis Deo date probably from the 4th Century.
  Fact 1.2: The Gloria in excelsis Deo is an integral part of the Ordinary of the Mass.
  Fact 1.3: Two settings of the Gloria by Vivaldi survive: RV 588 and RV 589.
  Fact 1.4: A third Vivaldi setting, RV 590, is mentioned only in the Kreuzherren catalogue and presumed lost.
  Fact 1.5: The RV 589 Gloria is a familiar and popular piece among sacred works by Vivaldi.
  Fact 1.6: The RV 589 Gloria was probably written at about the same time as the RV 588 Gloria.
  Fact 1.7: The RV 589 Gloria was possibly written in 1715.
Sentence 2: The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and is now a significant tourist attraction in the city.
  Fact 2.0: The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy.
  Fact 2.1: The Rialto Bridge connects the sestieri (districts) of San Marco and San Polo.
  Fact 2.2: The Rialto Bridge has been rebuilt several times since its first construction.
  Fact 2.3: The Rialto Bridge was first constructed as a pontoon bridge in the 12th century.
  Fact 2.4: The Rialto Bridge is now a significant tourist attraction in Venice.

Retrieved items:
<item 1>
Senator Robert D. Fleming Bridge
The Senator Robert D. Fleming Bridge, commonly known as the 62nd Street Bridge, is a truss bridge that carries Pennsylvania Route 8 across the Allegheny River
between the Pittsburgh neighborhoods of Morningside and Lawrenceville and Sharpsburg, Pennsylvania.
</item 1>

<item 2>
Hartford Bridge, Cheshire
The Hartford Bridge, or Blue Bridge, is a single-span road bridge crossing the River Weaver at Hartford, Cheshire in England. The bridge is located on the A556
as part of the Northwich bypass.
</item 2>

<item 3>
Gloria (Vivaldi)
Antonio Vivaldi wrote at least three settings of the hymn Gloria in excelsis Deo, whose words date probably from the 4th Century and which is an integral part
of the Ordinary of the Mass. Two survive: RV 588 and RV 589. A third, RV 590, is mentioned only in the Kreuzherren catalogue and presumed lost. The RV 589
Gloria is a familiar and popular piece among sacred works by Vivaldi. It was probably written at about the same time as the RV 588, possibly in 1715.
</item 3>

<item 4>
Sydney Harbour Bridge
of spans Clearance below 49 m (161 ft) at mid-span No. of lanes 8 Rail characteristics No. of tracks Track gauge 1,435 mm (4 ft 8 ⁄ in) standard gauge
Electrified 1500 V DC overhead History Constructed by Dorman Long & Co Construction start 28 July 1923 (1923 - 07 - 28) Construction end 19 January 1932 (1932 -
01 - 19) Inaugurated 19 March 1932 (1932 - 03 - 19) Opened 19 March 1932 (1932 - 03 - 19) Statistics Toll Time of day tolling (southbound only) Sydney Harbour
Bridge Location in Sydney
</item 4>

<item 5>
Overture in the French style, BWV 831
The key sequence continues into "Clavier-Übung II" (1735) with two larger works: the Italian Concerto, a seventh down (E to F), and the French Overture, an
augmented fourth up (F to B). Thus this sequence of customary tonalities for 18th-century keyboard compositions is complete, extending from the first letter of
his name (Bach's "home" key, B, in German is B) to the last letter of his name (B in German is H).
</item 5>

<item 6>
10th Avenue Bridge
The 10th Avenue Bridge crosses the Mississippi River near downtown Minneapolis, Minnesota and also in proximity to the University of Minnesota. The bridge was
formerly called the Cedar Avenue Bridge from days prior to the construction of the I-35W bridge when it connected to Cedar Ave. The bridge connects 10th Avenue
Southeast, on the east side of the Mississippi River to 19th Avenue South, on the west side. The bridge is considered the crowning achievement of Minneapolis
city engineer Kristoffer Olsen Oustad, who was one of four prominent Norwegian-American men who designed major structures in the region. It was added to the
National Register of Historic Places in 1989, and also marks the downstream boundary of the Saint Anthony Falls Historic District. During the days immediately
following the I-35W bridge collapse, the 10th Avenue Bridge was closed to traffic, then later reopened; it was one of the most used locations from which to view
the wreckage and the recovery efforts.
</item 6>

<item 7>
Francis Scott Key Bridge (Baltimore)
The Francis Scott Key Bridge, also known as the Outer Harbor Bridge or simply the Key Bridge, is a steel arch-shaped continuous through truss bridge spanning
the Patapsco River in Baltimore, Maryland, USA. The main span of is the third longest span of any continuous truss in the world. It is also the longest bridge
in the Baltimore area.
</item 7>

<item 8>
Assut de l'Or Bridge
The Assut de l'Or Bridge (Valencian: "Pont de l'Assut de l'Or", Spanish: "Puente de la Presa del Oro") is a white single-pylon cable-stayed bridge in Valencia,
Spain designed by Valencian architect and civil engineer Santiago Calatrava and completed in December 2008. The name "l'Assut de l'Or" is Valencian for "the Dam
of the Gold" and refers to a dam that was located nearby, although locally it is referred to as "El Jamonero" (The Ham Holder) or "Pont de l'Arpa", Spanish:
"Puente del Arpa" (The Harp Bridge). Calatrava called it the Serreria Bridge.
</item 8>

<item 9>
Gloria Braggiotti Etting
Gloria Braggiotti Etting (1909 – 3 September 2003) was a dancer, newspaper columnist, photographer, and author. Her brother was composer Mario Braggiotti and
her husband was artist Emlen Etting.
</item 9>

<item 10>
Ducharme Bridge
The Ducharme Bridge (French: "Pont Ducharme") is a covered bridge with a lattice truss structure, which crosses the Bostonnais River in the center of La
Bostonnais, Quebec. The bridge was built in 1946 and it is long. It was classified as a historic monument in 2006, because it was a late example of an
elaborated town bridge, a truss developed by the Departement of colonization of Quebec at the turn of the 20th century. It was named after Romulus Ducharme, MLA
of Laviolette in 1936-1939 and 1944-1966.
</item 10>

<item 11>
I-35W Saint Anthony Falls Bridge
The I-35W Saint Anthony Falls Bridge crosses the Saint Anthony Falls of the Mississippi River in Minneapolis, Minnesota in the U.S., carrying north-south
traffic on Interstate Highway 35W. The ten-lane bridge replaced the I-35W Mississippi River bridge, which collapsed on August 1, 2007. It was planned and is
maintained by the Minnesota Department of Transportation (Mn/DOT). The planning, design, and construction processes were completed more quickly than normal
because Interstate 35W is a critical artery for commuters and truck freight. The bridge opened September 18, 2008, well ahead of the original goal of December
24.
</item 11>

<item 12>
Bulkeley Bridge
The Bulkeley Bridge (also known as Hartford Bridge, Bridge No. 980A) is the oldest of three highway bridges over the Connecticut River in Hartford, Connecticut.
A stone arch bridge composed of nine spans, the bridge carries Interstate 84, U.S. Route 6, and U.S. Route 44 across the river, connecting Hartford to East
Hartford. As of 2005 the bridge carried an average daily traffic of 142,500 cars. The arches are mounted on stone piers, and vary in length from to ; the total
length of the bridge is .
</item 12>

<item 13>
Royal Albert Bridge
The Royal Albert Bridge was designed by Isambard Kingdom Brunel. Surveying started in 1848 and construction commenced in 1854. The first main span was
positioned in 1857 and the completed bridge was opened by Prince Albert on 2 May 1859. Brunel died later that year and his name was then placed above the
portals at either end of the bridge as a memorial. Work was carried out during the twentieth century to replace the approach spans and strengthen the main
spans. It has attracted sightseers since its construction and has appeared in many paintings, photographs, guidebooks, postage stamps and on the UK £2 coin.
Anniversary celebrations took place in 1959 and 2009.
</item 13>

<item 14>
Cincinnati Southern Bridge
The Cincinnati Southern Bridge, officially the Cincinnati Southern Railroad Swinging Truss Bridge, is a swing bridge that carries the Norfolk Southern Railway
over the Ohio River between Cincinnati, Ohio and Ludlow, Kentucky in the United States. The bridge is composed of four through truss spans: a main span on the
northern side of the bridge, a currently unused swing span on the southern side, and two additional spans over the main shipping channels in the center of the
bridge. The bridge crosses the Ohio River just downstream from downtown Cincinnati, and can be seen clearly from the lower level of the nearby Brent Spence
Bridge.
</item 14>

<item 15>
San Pietro in Ciel d'Oro
San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in
the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick,
with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which
lies before its façade.
</item 15>

<item 16>
Minneapolis BNSF Rail Bridge
Minneapolis BNSF Rail Bridge is a combination plate girder bridge and truss bridge that spans the main channel of the Mississippi River between downtown
Minneapolis, Minnesota and Nicollet Island in Minneapolis. It is located adjacent to the current Federal Reserve Bank of Minneapolis.
</item 16>

<item 17>
Overture in the French style, BWV 831
The Overture in the French style, BWV 831, original title Ouvertüre nach Französischer Art, also known as the French Overture and published as the second half
of Clavier-Übung II in 1735 (paired with the "Italian Concerto"), is a suite in B minor for two-manual harpsichord written by Johann Sebastian Bach. An earlier
version of this work exists, in the key of C minor (BWV 831a); the work was transposed into B minor to complete the cycle of tonalities in Parts One and Two of
the Clavier-Übung. The keys of the six Partitas (B major, C minor, A minor, D major, G major, E minor) form a sequence of intervals going up and then down by
increasing amounts: a second up (B to C), a third down (C to A), a fourth up (A to D), a fifth down (D to G), and finally a sixth up (G to E).
</item 17>

<item 18>
Griselda (A. Scarlatti)
Griselda is an opera seria in three acts by the Italian composer Alessandro Scarlatti, the last of Scarlatti’s operas to survive completely today. The libretto
is by Apostolo Zeno, with revisions by an anonymous author. Zeno wrote his work in 1701 and it had already been set by Pollarolo and Antonio Maria Bononcini
(Albinoni, Giovanni Bononcini and Vivaldi would later produce versions). It is based on the story of Patient Griselda from Boccaccio's "Decameron". Scarlatti's
opera was first performed at the Teatro Capranica, Rome in January, 1721 with an all-male cast (five castratos and a tenor).
</item 18>

<item 19>
DeSoto Bridge
After the collapse of the I-35W Mississippi River bridge in Minneapolis on August 1, 2007, Minnesota Governor Tim Pawlenty ordered the DeSoto Bridge and two
other bridges in Minnesota to be inspected. The three bridges have a design similar to that of the former I-35W bridge.
</item 19>

<item 20>
Manon Gropius
Alma Manon Gropius (October 5, 1916 – April 22, 1935) was the daughter of the architect Walter Gropius and the composer and diarist Alma Mahler and the
stepdaughter of the novelist and poet Franz Werfel. She is a "Randfigur" (peripheral person) whose importance lies in her key relationships to major figures: a
muse who inspired the composer Alban Berg as well as Werfel and the Nobel Prize-winning writer Elias Canetti. Manon Gropius is most often cited as the "angel"
and dedicatee of Berg's Violin Concerto (1935).
</item 20>

<item 21>
Marquette–Joliet Bridge
The Marquette–Joliet Bridge is a bridge crossing the Mississippi River, connecting Marquette, Iowa and Prairie du Chien, Wisconsin. Local residents refer to the
bridge as the Prairie Bridge or the Marquette Bridge; both terms are used equally.
</item 21>

<item 22>
Sonata pian' e forte
Sonata pian' e forte was written by Giovanni Gabrieli, an Italian composer and organist in 1597. This is the earliest known piece of music to call for specific
brass instruments.
</item 22>

<item 23>
Richmond Bridge, London
Richmond Bridge is an 18th-century stone arch bridge that crosses the River Thames at Richmond, connecting the two halves of the present-day London Borough of
Richmond upon Thames. It was designed by James Paine and Kenton Couse.
</item 23>

<item 24>
Sydney Harbour Bridge
Sydney Harbour Bridge Coordinates 33 ° 51 ′ 08 ''S 151 ° 12 ′ 38'' E ﻿ / ﻿ 33.85222 ° S 151.21056 ° E ﻿ / - 33.85222; 151.21056 Coordinates: 33 ° 51 ′ 08 ''S
151 ° 12 ′ 38'' E ﻿ / ﻿ 33.85222 ° S 151.21056 ° E ﻿ / - 33.85222; 151.21056 Carries Bradfield Highway North Shore railway line 1 pedestrian way 1 cycleway
Crosses Port Jackson (Sydney Harbour) Locale Sydney, Australia (Map) Official name Sydney Harbour Bridge Owner Government of New South Wales Maintained by Roads
and Maritime Services Heritage status Historic listed place Australian Heritage Database 105888 Preceded by Gladesville Bridge Characteristics Design Through
arch bridge Total length 1,149 m (3,770 ft) Width 48.8 m (160 ft) Height 134 m (440 ft) Longest span 503 m (1,650 ft) No. of spans Clearance below 49 m (161 ft)
at mid-span No.
</item 24>

<item 25>
Mechtilde of the Blessed Sacrament
Mechtilde of the Blessed Sacrament (birth name Catherine de Bar, 31 December 1614 – 6 April 1698), was born at Saint-Dié, Lorraine in northeastern France.
</item 25>

<item 26>
Freixo Bridge
The Freixo Bridge () which was inaugurated in 1995 is a Portuguese bridge over the Douro river, connecting Vila Nova de Gaia and Porto. The purpose of its
construction was to create an alternative to Arrábida and D. Luis I bridges. The designers of he bridge are António Reis and Daniel de Sousa. The bridge with
total length of 705 m has 8 spans.
</item 26>

<item 27>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 27>

<item 28>
Imbaba Bridge
The Imbaba Bridge is a major railway bridge located in Cairo, Egypt across the Nile River. It is located about 935 kilometers downstream from Aswan Dam. Imbaba
Bridge is currently the only railway bridge across the Nile in Cairo. The current version of the bridge was built between 1912 and 1924 by the Belgian firm
Baume-Marpent.
</item 28>

<item 29>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 29>

<item 30>
Tappan Zee Bridge (2017–present)
The New Tappan Zee Bridge, also known as the New NY Bridge and officially named the Governor Mario M. Cuomo Bridge after the late former governor Mario Cuomo,
is a twin cable - stayed bridge being built to replace the current original Tappan Zee Bridge over New York's Hudson River. The new bridges are to the north of
and roughly parallel to the existing Tappan Zee Bridge, and cross the Hudson River in a parallel east - to - west direction. In the final configuration, the
north span will carry the northbound traffic of I - 87, westbound traffic of I - 287, and a bicycle / pedestrian path, with the south span that will carry
southbound and eastbound traffic of I - 87 and I - 287, respectively. Construction began in 2013, and at 1: 36 A.M. on August 26, 2017, the north span
officially opened to westbound traffic. Eastbound traffic was switched onto the same span on October 6, 2017.
</item 30>

<item 31>
Jennings Randolph Bridge
The Jennings Randolph Bridge, built in 1977, is the largest Pratt truss bridge in North America. It spans over the Ohio River between Chester, West Virginia and
East Liverpool, Ohio. The bridge is located on U.S. Route 30 and is named after U.S. Senator Jennings Randolph (D-WV). It replaced the 1897 Chester Bridge.
</item 31>

<item 32>
Chromatic Fantasia and Fugue
The Chromatic Fantasia and Fugue in D minor, , is a work for harpsichord by Johann Sebastian Bach. Bach probably composed it during his time in Köthen from 1717
to 1723. The piece was already regarded as a unique masterpiece during his lifetime. It is now often played on piano.
</item 32>

<item 33>
Bridge of Sighs
The Bridge of Sighs (Italian: Ponte dei Sospiri) is a bridge located in Venice, northern Italy. The enclosed bridge is made of white limestone, has windows with
stone bars, passes over the Rio di Palazzo, and connects the New Prison (Prigioni Nuove) to the interrogation rooms in the Doge's Palace. It was designed by
Antonio Contino (whose uncle Antonio da Ponte had designed the Rialto Bridge) and was built in 1600.
</item 33>

<item 34>
Konrad Adenauer Bridge
The Konrad Adenauer Bridge (in German: Konrad-Adenauer-Brücke) is one of two road bridges crossing the Rhine between the German cities of Mannheim and
Ludwigshafen am Rhein. The other bridge is the Kurt Schumacher Bridge.
</item 34>

<item 35>
General William C. Westmoreland Bridge
The General William C. Westmoreland Bridge connects the city of North Charleston with the West Ashley area of Charleston in South Carolina. Composed of twin
spans, it carries two lanes of Interstate 526 in each direction across the Ashley River and the surrounding marshes. It is often referred to as simply the
"Westmoreland Bridge".
</item 35>

<item 36>
Carroll Lee Cropper Bridge
The Carroll Lee Cropper Bridge is a continuous steel arch-shaped truss bridge over the Ohio River between Indiana and Kentucky. Built in 1977, the four-lane
arched truss span provides a western Ohio River crossing for the Interstate 275 beltway around the Cincinnati area. The section of Interstate 275 on the Cropper
bridge is the only Interstate highway in the Cincinnati, Ohio area that goes between Indiana and Kentucky. The bridge is the only highway bridge crossing for
west of the Cincinnati downtown area. The Markland Locks and Dam, which carries Indiana State Road 101 and Kentucky Route 1039, is south and west of the Cropper
Bridge.
</item 36>

<item 37>
Aurora Bridge
The Aurora Bridge (officially called the George Washington Memorial Bridge) is a cantilever and truss bridge that carries State Route 99 (Aurora Avenue North)
over the west end of Seattle's Lake Union and connects Queen Anne and Fremont. The bridge is located just east of the Fremont Cut, which itself is spanned by
the Fremont Bridge.
</item 37>

<item 38>
Delaware Memorial Bridge
The Delaware Memorial Bridge is a twin suspension bridge crossing the Delaware River. The toll bridges carry Interstate 295 and U.S. Route 40 between Delaware
and New Jersey. The bridge was designed by the firm known today as HNTB with consulting help from engineer Othmar Ammann, whose other designs include the Walt
Whitman Bridge (which is similar in appearance, except for the fact that it is a single span) and Verrazzano-Narrows Bridge. It is also one of only two
crossings of the Delaware River with both U.S. Highway and Interstate Highway designations, the other being the Benjamin Franklin Bridge.
</item 38>

<item 39>
Hochdonn High Bridge
The Hochdonn High Bridge ("Hochbrücke Hochdonn" in German) is a railway bridge in the Marsh Railway crossing the Kiel Canal near Hochdonn, Germany. It is a
riveted steel bridge, "exposed to extreme railway traffic".
</item 39>

<item 40>
Johann Grabbe
A child prodigy, he became a member of the Bückeburg Court choir at 11, learned the organ from Cornelius Conradus, succeeded him as organist, and was then, like
Heinrich Schütz, awarded a scholarship to study with Giovanni Gabrieli in Venice. While there, Grabbe published his "Primo libro" of madrigals as his graduation
thesis.
</item 40>

<item 41>
Antietam Avenue Bridge
The Antietam Avenue Bridge was located where Antietam Avenue passed over the Dequindre Cut (formerly owned by the Grand Trunk Western Railroad) in Detroit,
Michigan. It has been demolished due to structural deficiencies and will be reconstructed. The original bridge was listed on the National Register of Historic
Places in 2000.
</item 41>

<item 42>
Bridge of the Gods (land bridge)
The Bridge of the Gods was a natural dam created by the Bonneville Slide, a major landslide that dammed the Columbia River near present-day Cascade Locks,
Oregon in the Pacific Northwest of the United States. The river eventually breached the bridge and washed much of it away, but the event is remembered in local
legends of the Native Americans as the "Bridge of the Gods".
</item 42>

<item 43>
Zhongshan Bridge
The Zhongshan Bridge was the first permanent bridge over the Yellow River. The bridge located in Lanzhou, Gansu. Construction of the bridge began in 1907 and
the bridge was completed in 1909.
</item 43>

<item 44>
Rialto Bridge
The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting
the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and
is now a significant tourist attraction in the city.
</item 44>

<item 45>
San Luis Bridge
The San Luis Bridge, also known as State Bridge or Bridge over Culebra Creek, is a historic open spandrel arch bridge that crosses Culebra Creek in San Luis,
Colorado. It was built in 1911 as a road bridge, but now serves pedestrian traffic. It is listed on the National Register of Historic Places.
</item 45>

<item 46>
Mass in G major, K. 49
Mozart wrote the Mass in G major at the age of 12. It was however neither his first setting of a part of the mass ordinary — two years earlier he had already
composed a Kyrie (K. 33) —, nor was it his largest composition with a religious theme up to date: his sacred musical play "Die Schuldigkeit des ersten Gebots"
had been premiered in the previous year.
</item 46>

<item 47>
Werra Viaduct, Hedemünden
The Werra viaducts near Hedemünden, Germany are two bridges crossing the valley of the river Werra. They are located in southern Lower Saxony and provide
crossings for the A 7 motorway and the Hanover-Würzburg high-speed rail line. The bridges are located 33 metres apart from each other.
</item 47>

<item 48>
I-35W Mississippi River bridge
The I-35W Mississippi River bridge (officially known as Bridge 9340) was an eight-lane, steel truss arch bridge that carried Interstate 35W across the Saint
Anthony Falls of the Mississippi River in Minneapolis, Minnesota, United States. The bridge opened in 1967 and was Minnesota's third busiest, carrying 140,000
vehicles daily. It had a catastrophic failure during the evening rush hour on August 1, 2007, killing 13 people and injuring 145. The NTSB cited a design flaw
as the likely cause of the collapse, noting that a too-thin gusset plate ripped along a line of rivets, and additional weight on the bridge at the time
contributed to the catastrophic failure.
</item 48>

<item 49>
Blackfriars Railway Bridge
Blackfriars Railway Bridge is a railway bridge crossing the River Thames in London, between Blackfriars Bridge and the Millennium Bridge.
</item 49>

<item 50>
Bridge in Clinton Township
Bridge in Clinton Township is a historic Pratt through truss bridge located in Clinton Township, Venango County, Pennsylvania. It was built by the Smith Bridge
Company of Toledo, Ohio in 1887. It measures and crosses the Scrubgrass Creek.
</item 50>
=== END ITEM id=bf84b0cf1bb557dc ===

=== ITEM id=0548512471ab4025 ===
Gold sentences and facts:
Sentence 0: The Pacific Ocean, the moisture - laden air above it, and the storms moving from it over the Oregon coast, are major factors in the state's precipitation patterns. As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply, cools, and loses moisture through condensation, which produces heavy rain. The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in these coastal mountains. At lower elevations along the coast, orographic precipitation is less intense but still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
  Fact 0.0: The Pacific Ocean, the moisture-laden air above it, and the storms moving from it over the Oregon coast are major factors in the state's precipitation patterns.
  Fact 0.1: As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply and cools.
  Fact 0.2: As humid ocean air rises over the Coast Range, it loses moisture through condensation, which produces heavy rain.
  Fact 0.3: The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in the coastal mountains.
  Fact 0.4: At lower elevations along the coast, orographic precipitation is less intense.
  Fact 0.5: At lower elevations along the coast, orographic precipitation still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
Sentence 1: Sandy High School (formerly known as Sandy Union High School) is a public high school in Sandy, Oregon, United States, established in 1917. Originally located in a two-story schoolhouse, the high school was given its own standalone brick structure, used now as Cedar Ridge Middle School, in 1923, to accommodate a growing student body as the Portland metropolitan area and surrounding cities expanded in population.
  Fact 1.0: Sandy High School, formerly known as Sandy Union High School, is a public high school in Sandy, Oregon, United States.
  Fact 1.1: Sandy High School was established in 1917.
  Fact 1.2: Sandy High School was originally located in a two-story schoolhouse.
  Fact 1.3: In 1923, Sandy High School was given its own standalone brick structure.
  Fact 1.4: The brick structure is now used as Cedar Ridge Middle School.
  Fact 1.5: The brick structure was given to accommodate a growing student body as the Portland metropolitan area and surrounding cities expanded in population.

Retrieved items:
<item 1>
Plymouth
Rainfall tends to be associated with Atlantic depressions or with convection. The Atlantic depressions are more vigorous in autumn and winter and most of the
rain which falls in those seasons in the south-west is from this source. Average annual rainfall is around 980 millimetres (39 in). November to March have the
highest mean wind speeds, with June to August having the lightest winds. The predominant wind direction is from the south-west.
</item 1>

<item 2>
Service High School
Robert Service High School is a public high school in Anchorage, Alaska. It had an enrollment of 1,779 students as of August 2, 2016. Serving grades 9 through
12, the school was named for the poet Robert W. Service. Part of the Anchorage School District, the school opened in 1971 and was the last of four high schools
built by the district (its lineal predecessor, the Anchorage Independent School District) within a decade. Service High originally operated as Service-Hanshew;
as was the case common within Anchorage during that time, junior and senior high schools shared a single building. Included in the case with other junior-senior
high schools in Anchorage, a separate structure was built to educate the junior student body and referred as Hanshew Middle School in the period of the 1980s
oil glut. This is located approximately two miles west of Service along the Lake Otis Parkway. The school completed a partial renovation in 2005. The official
school colors are green and gold, and its mascot is the cougar. Service High School's current principal is Frank Hauser.
</item 2>

<item 3>
List of Canada hurricanes
October 29 -- 30, 2012: Hurricane Sandy crossed into Canada on October 29 through to early October 30, bringing heavy rain, high winds, and in some places,
snow, to Ontario, Quebec and the Maritimes.
</item 3>

<item 4>
Sand, Hedmark
Sand is the administrative centre of Nord-Odal municipality, Norway. It is located at between two lakes; Råsen and the northwestern arm of Storsjøen. Its
population (SSB 2012) is 1019.
</item 4>

<item 5>
Sandy High School
Sandy High School (formerly known as Sandy Union High School) is a public high school in Sandy, Oregon, United States, established in 1917. Originally located
in a two-story schoolhouse, the high school was given its own standalone brick structure, used now as Cedar Ridge Middle School, in 1923, to accommodate a
growing student body as the Portland metropolitan area and surrounding cities expanded in population.
</item 5>

<item 6>
Del Campo High School
Del Campo High School Location Fair Oaks, California Information Type Public high school Established 1963 School district San Juan Unified School District
Principal Josh Gumacal Grades 9 to 12 Enrollment 1,803 (2014 - 15) Campus Suburban Color (s) Blue & Gold Team name Cougars Rivals Casa Roble High School, Bella
Vista High School Newspaper Roar Website Del Campo High School Online
</item 6>

<item 7>
Crestwood High School (Georgia)
Crestwood High School, on Colonel Drive (Dunwoody, Georgia, United States) in what is now known as Sandy Springs, opened in the Fall of 1972 to relieve
overcrowding at nearby Roswell High School and North Springs High School.
</item 7>

<item 8>
Middletown High School (California)
Middletown High School (MHS) is a small public high school located in Middletown, California, United States. It is the only comprehensive high school in the
Middletown Unified School District.
</item 8>

<item 9>
Westerly High School
Westerly High School is a public high school located in Westerly, Rhode Island, United States. The school is part of Westerly Public Schools.
</item 9>

<item 10>
Tamborine Mountain State High School
Tamborine Mountain State High School (TMSHS) is a co-educational, state secondary school located on Tamborine Mountain, Queensland, Australia. Education
Queensland has implemented an enrollment catchment area for Tamborine Mountain State High School.
</item 10>

<item 11>
Cuyamaca Outdoor School
Opened in 1946, Cuyamaca Outdoor School, the first Outdoor School in California and the only Outdoor School in San Diego County that is certified by ROSS
(Residential Outdoor Science Schools) and COSA (California Outdoor Schools Administration), is owned by San Diego County Office of Education and located in the
Cuyamaca Rancho State Park and Cleveland National Forest in Descanso, California. During the school year students, generally 6th graders, come to learn subjects
related to outdoor education, staying between four and five days. On campus there are several dormitory facilities, a dining hall, multipurpose room, activity
building and infirmary. The construction of several new buildings on campus has been "certified gold" by the U.S. Green Building Council.
</item 11>

<item 12>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 12>

<item 13>
Rio Linda High School
Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified
School District, and was formerly part of the Grant Unified School District.
</item 13>

<item 14>
Monmouth-Roseville High School
Monmouth-Roseville High School, or MRHS, is a public four-year high school located at 325 West 1st Avenue in Monmouth, Illinois, a city of Warren County,
Illinois, in the Midwestern United States. MRHS is part of Monmouth-Roseville Community Unit School District 238, which also includes Monmouth-Roseville Junior
High School, Central Intermediate School, Harding Primary School, and Lincoln Early Childhood School. The campus is located in Monmouth, IL, 17 miles west of
Galesburg, Illinois, and serves a mixed city, village, and rural residential community. The school is in the Galesburg micropolitan statistical area which
includes all of Knox and Warren counties. The school is located less than 1 mile from Monmouth College.
</item 14>

<item 15>
Ashland Community High School
Ashland Community High School was located in Ashland, Maine, USA. It was part of Maine School Administrative District 32, or MSAD 32, which serves Ashland,
Garfield Plantation, Masardis, Oxbow, Portage Lake and Sheridan, Maine. There was a student population of 200 in school grades 7–12, with eighteen faculty
members as well as administrators, a counselor and three support personnel. The school had achieved accredited status with the New England Association of
Schools and Colleges.
</item 15>

<item 16>
Sierra Linda High School
Sierra Linda High School is a high school located in the west part of Phoenix, Arizona, USA, administered by the Tolleson Union High School District. It had
1,787 students as of October 1, 2013. It opened in 2008; due to facility issues, students attended the first semester of classes at La Joya Community High
School, then moved into the campus in January 2009. Students of the 2012 cohort were the first graduating class, with approximately 355 students.
</item 16>

<item 17>
Climate of Oregon
The Pacific Ocean, the moisture - laden air above it, and the storms moving from it over the Oregon coast, are major factors in the state's precipitation
patterns. As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply, cools, and loses moisture through condensation, which
produces heavy rain. The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in these coastal mountains. At lower
elevations along the coast, orographic precipitation is less intense but still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
</item 17>

<item 18>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 18>

<item 19>
Ozona High School
Ozona High School is a public high school located in Ozona, Texas (USA) and classified as a 2A school by the UIL. It is part of the Crockett County Consolidated
Common School District which covers all of Crockett County. Although the district is county-wide, the high school goes by Ozona. Ozona High School is known for
the Lion Band. Although there is a lack of an FFA, CDE and LDE program, there is a stock show and 4-H program that is strong in the community. In 2015, the
school was rated "Met Standard" by the Texas Education Agency.
</item 19>

<item 20>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 20>
=== END ITEM id=0548512471ab4025 ===
