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

=== ITEM id=b89e302f57a85758 ===
Gold sentences and facts:
Sentence 0: In 2015 the National Gallery of Art loaned the "Small Cowper Madonna" to the Worcester Art Museum in Massachusetts (U.S.) to be exhibited alongside "The Virgin and Child (The Northbrook Madonna)". The Northbrook Madonna is in the Worcester Art Museum's permanent collection and was once attributed to Raphael. One hope of the exhibition was to identify the Master of the Northbrook Madonna.
  Fact 0.0: In 2015 the National Gallery of Art loaned the "Small Cowper Madonna" to the Worcester Art Museum in Massachusetts (U.S.).
  Fact 0.1: The Small Cowper Madonna was loaned to be exhibited alongside "The Virgin and Child (The Northbrook Madonna)".
  Fact 0.2: The Northbrook Madonna is in the Worcester Art Museum's permanent collection.
  Fact 0.3: The Northbrook Madonna was once attributed to Raphael.
  Fact 0.4: One hope of the 2015 exhibition was to identify the Master of the Northbrook Madonna.
Sentence 1: The National Gallery of Art, and its attached Sculpture Garden, is a national art museum in Washington, D.C., located on the National Mall, between 3rd and 9th Streets, at Constitution Avenue NW. Open to the public and free of charge, the museum was privately established in 1937 for the American people by a joint resolution of the United States Congress. Andrew W. Mellon donated a substantial art collection and funds for construction. The core collection includes major works of art donated by Paul Mellon, Ailsa Mellon Bruce, Lessing J. Rosenwald, Samuel Henry Kress, Rush Harrison Kress, Peter Arrell Browne Widener, Joseph E. Widener, and Chester Dale. The Gallery's collection of paintings, drawings, prints, photographs, sculpture, medals, and decorative arts traces the development of Western Art from the Middle Ages to the present, including the only painting by Leonardo da Vinci in the Americas and the largest mobile created by Alexander Calder.
  Fact 1.0: The National Gallery of Art, and its attached Sculpture Garden, is a national art museum in Washington, D.C.
  Fact 1.1: The National Gallery of Art is located on the National Mall, between 3rd and 9th Streets, at Constitution Avenue NW.
  Fact 1.2: The National Gallery of Art is open to the public and free of charge.
  Fact 1.3: The National Gallery of Art was privately established in 1937 for the American people.
  Fact 1.4: The National Gallery of Art was established by a joint resolution of the United States Congress.
  Fact 1.5: Andrew W. Mellon donated a substantial art collection to the National Gallery of Art.
  Fact 1.6: Andrew W. Mellon donated funds for construction of the National Gallery of Art.
  Fact 1.7: The core collection of the National Gallery of Art includes major works donated by Paul Mellon, Ailsa Mellon Bruce, Lessing J. Rosenwald, Samuel Henry Kress, Rush Harrison Kress, Peter Arrell Browne Widener, Joseph E. Widener, and Chester Dale.
  Fact 1.8: The Gallery's collection of paintings, drawings, prints, photographs, sculpture, medals, and decorative arts traces the development of Western Art from the Middle Ages to the present.
  Fact 1.9: The National Gallery of Art has the only painting by Leonardo da Vinci in the Americas.
  Fact 1.10: The National Gallery of Art has the largest mobile created by Alexander Calder.

Retrieved items:
<item 1>
Violante (Titian)
Violante is an oil painting attributed to Titian, dated to around 1515 and now held at the Kunsthistorisches Museum in Vienna.
</item 1>

<item 2>
Sky Mirror
Sky Mirror is a public sculpture by artist Anish Kapoor. Commissioned by the Nottingham Playhouse, it is installed outside the theatre in Wellington Circus,
Nottingham, England. "Sky Mirror" is a -wide concave dish of polished stainless steel weighing and angled up towards the sky. Its surface reflects the
ever-changing environment.
</item 2>

<item 3>
La Schiavona
Portrait of a Lady, also known as La Schiavona (the woman from Dalmatia), is a 1510–12 portrait by Titian of an unknown woman.
</item 3>

<item 4>
John Everett Millais
Sir John Everett Millais, 1st Baronet ( , ; 8 June 1829 – 13 August 1896) was an English painter and illustrator who was one of the founders of the
Pre-Raphaelite Brotherhood. He was a child prodigy who, aged eleven, became the youngest student to enter the Royal Academy Schools. The Pre-Raphaelite
Brotherhood was founded at his family home in London, at 83 Gower Street (now number 7). Millais became the most famous exponent of the style, his painting
"Christ in the House of His Parents" (1850) generating considerable controversy, and painting perhaps the embodiment of the school, "Ophelia", in 1850-51.
</item 4>

<item 5>
Bodies: The Exhibition
The exhibit is set up so that one starts at the skeletal system, and more layers (muscular, nervous, circulatory, digestive, respiratory, urinary, and
reproductive systems; as well as fetal development and the treated body) are added in successive rooms. Containing about twenty bodies in total, each exhibition
uses real human bodies that have been preserved permanently by a process called ``polymer preservation ''so that they will not decay. This exhibition is
organized by the publicly traded corporation, Premier Exhibitions Incorporated, which also staged Bodies Revealed first in Seoul, South Korea and more recently
in the US. The company received the cadavers for research from the Chinese government, who donated them because all the bodies at the time of death had no close
next of kin or immediate families to claim the bodies. The dissections took place at the Dalian University in Liaoning, China and the resulting specimens were
leased to Premier Exhibitions for the five - year duration of the show.
</item 5>

<item 6>
History of the Rosary
Several Roman Catholic Marian churches around the world have also been named after the rosary, e.g. Our Lady of the Rosary Basilica, in Rosario Argentina, the
Rosary Basilica in Lourdes and Nossa Senhora do Rosário in Porto Alegre, Brazil.
</item 6>

<item 7>
Malchiostro Annunciation
Malchiostro Annunciation is a painting by the Italian Renaissance artist Titian, completed around 1520, and housed in the Cathedral of Treviso, northern Italy.
</item 7>

<item 8>
Small Cowper Madonna
In 2015 the National Gallery of Art loaned the "Small Cowper Madonna" to the Worcester Art Museum in Massachusetts (U.S.) to be exhibited alongside "The Virgin
and Child (The Northbrook Madonna)". The Northbrook Madonna is in the Worcester Art Museum's permanent collection and was once attributed to Raphael. One hope
of the exhibition was to identify the Master of the Northbrook Madonna.
</item 8>

<item 9>
Mosaic
In the following century Ravenna, the capital of the Western Roman Empire, became the center of late Roman mosaic art (see details in Ravenna section). Milan
also served as the capital of the western empire in the 4th century. In the St Aquilinus Chapel of the Basilica of San Lorenzo, mosaics executed in the late 4th
and early 5th centuries depict Christ with the Apostles and the Abduction of Elijah; these mosaics are outstanding for their bright colors, naturalism and
adherence to the classical canons of order and proportion. The surviving apse mosaic of the Basilica of Sant'Ambrogio, which shows Christ enthroned between
Saint Gervasius and Saint Protasius and angels before a golden background date back to the 5th and to the 8th century, although it was restored many times
later. The baptistery of the basilica, which was demolished in the 15th century, had a vault covered with gold-leaf tesserae, large quantities of which were
found when the site was excavated.
</item 9>

<item 10>
Santa Maria in Porto Altarpiece
The Santa Maria in Porto Altarpiece is a painting by the Italian Renaissance painter Ercole de' Roberti, executed in 1479-1481 and housed in the Pinacoteca di
Brera, Milan, northern Italy.
</item 10>

<item 11>
Giuseppe Veneziano
Following the designers Dolce and Gabbana spotting a Veneziano painting of Christ on the cross wearing a pair of their brand name underwear briefs in the Venice
Biennale they commissioned the artist to do a portrait of them with the Madonna portrayed as the likeness of the chanteuse and performer Madonna Ciccone and the
courtiers as two putti at her feet.
</item 11>

<item 12>
Buckingham Palace
At the centre of this wing is the famous balcony with the Centre Room behind its glass doors. This is a Chinese-style saloon enhanced by Queen Mary, who,
working with the designer Sir Charles Allom, created a more "binding" Chinese theme in the late 1920s, although the lacquer doors were brought from Brighton in
1873. Running the length of the piano nobile of the east wing is the great gallery, modestly known as the Principal Corridor, which runs the length of the
eastern side of the quadrangle. It has mirrored doors, and mirrored cross walls reflecting porcelain pagodas and other oriental furniture from Brighton. The
Chinese Luncheon Room and Yellow Drawing Room are situated at each end of this gallery, with the Centre Room obviously placed in the centre.
</item 12>

<item 13>
Hall of Great Western Performers
The Hall of Great Western Performers is a Hall of Fame at the National Cowboy & Western Heritage Museum in Oklahoma City, Oklahoma, United States. It is
sometimes referred to as the "Western Performers Hall of Fame". It is a presentation that explores the various ways the west has been interpreted in literature
and film.
</item 13>

<item 14>
Christ on the Cross
Christ on the Cross, Christ between the two murderers or Le Coup de Lance is a 1620 painting of the Crucifixion of Jesus by Peter Paul Rubens, originally
intended for the Convent of the Friars Minor. It is now in the Koninklijnk Museum voor Schone Kunsten in Antwerp.
</item 14>

<item 15>
Demarest House (Oakland, New Jersey)
Demarest House is located in Oakland, Bergen County, New Jersey, United States. The house was added to the National Register of Historic Places on January 10,
1983.
</item 15>

<item 16>
Portrait of Pietro Aretino
The Portrait of Pietro Aretino is a portrait of the Renaissance poet Pietro Aretino by Titian, painted around 1545, possibly for Cosimo I de' Medici. It is now
in the sali di Venere of Palazzo Pitti in Florence.
</item 16>

<item 17>
Alessandro Zezzos
He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of
the People".
</item 17>

<item 18>
Cynthia Ona Innis
Cynthia Ona Innis (born 1969) is an American painter, sculptor and visual artist raised in San Diego and based out of Oakland. Her work has been described as
"paintings one doesn't look at so much as immerse oneself in", as well as "sensual", "organic" and "science fiction-y" where "a futuristic heaven-meets-hell".
Innis graduated with a B.A. from the University of California at Berkeley and earned her post-graduate M.F.A. from Rutgers University in New Brunswick, New
Jersey. She has received the San Francisco Arts Commission Honorarium, the James D. Phelan Award in printmaking, a MacDowell Colony Fellowship and Residency
award, and the James D. Phelan Award in painting, among other awards and recognition.
</item 18>

<item 19>
Ruby Loftus Screwing a Breech Ring
Ruby Loftus Screwing a Breech Ring is a 1943 painting by the British painter Laura Knight depicting a young woman, Ruby Loftus (1921–2004), working at an
industrial lathe as part of the British war effort in World War II. The painting was commissioned by the War Artists' Advisory Committee (WAAC), and is now part
of the Imperial War Museum's art collection. The painting brought instant fame to Loftus, and has been likened to the American figure of "Rosie the Riveter".
</item 19>

<item 20>
Charles Henry Turner (painter)
Charles Henry Francis Turner (7 August 1848 – 24 November 1908) was an American watercolourist and oil painter of landscapes, portraits, illustrations, and
genre scenes, who from 1877 studied with Otto Grundmann (1844–1890), founder of the "Boston School", at the Boston Museum of Fine Arts School. Turner was a
member of the Unity Art Club and the Boston Art Club, of which he later became president.
</item 20>

<item 21>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 21>

<item 22>
Portrait of a Young Englishman
Portrait of a Young Englishman ("Portrait of a Young Man with Grey Eyes") is a 1540–45 portrait by Titian, now held in the Palazzo Pitti. Its subject is
unidentified, but may be Henry Howard, Ottavio Farnese or Ippolito Rominaldi.
</item 22>

<item 23>
Riding into the Sunset
Riding into the Sunset is a bronze sculpture by Electra Waggoner Biggs, depicting Will Rogers on his horse, Soapsuds. There are four castings, located in Fort
Worth, Texas, Claremore, Oklahoma, Lubbock, Texas, and Dallas, Texas.
</item 23>

<item 24>
Medici Madonna
The Medici Madonna is a marble sculpture carved by Italian Renaissance master Michelangelo Buonarroti that measures about 88.98 inches (226 cm) in height.
Dating from 1521–1534 the sculpture is a piece of the altar decoration of the "Sagrestia Nuova" in the Basilica of San Lorenzo, Florence.
</item 24>

<item 25>
Blue Horses
Blue Horses or Die grossen blauen Pferde ("The Large Blue Horses") is a 1911 painting by German painter and printmaker Franz Marc (1880–1916).
</item 25>

<item 26>
Holy Allegory
The Holy Allegory is a painting by the Italian Renaissance master Giovanni Bellini, dating from c. 1490 to 1500. It is in the Uffizi gallery in Florence, Italy.
</item 26>

<item 27>
Clara database
The Clara database is a database named after Clara Peeters that is operated by the National Museum of Women in the Arts. It contains biographical information on
18,000 women visual artists of all time periods and nationalities. The information was drawn primarily from materials in NMWA's own archives, but various
portraits used to document the entries were obtained from other libraries in the NMWA's network. The database was updated between 2008 and 2012 and the museum
has plans to incorporate it into their main website.
</item 27>

<item 28>
Canova Lions
The Canova Lions, located in front of the Corcoran Gallery of Art in Washington, D.C., are copies of a pair of lions sculpted by Antonio Canova in 1792 for the
tomb of Pope Clement XIII in St Peter's in Rome. The originals were sculpted from marble; these were cast in bronze from molds of the originals. The pieces were
installed in 1860.
</item 28>

<item 29>
Madonna (entertainer)
Life with My Sister Madonna, a book by Madonna's brother Christopher, debuted at number two on The New York Times bestseller list. The book caused some friction
between Madonna and her brother, because of the unsolicited publication. Problems also arose between Madonna and Ritchie, with the media reporting that they
were on the verge of separation. Ultimately, Madonna filed for divorce from Ritchie, citing irreconcilable differences, which was finalized in December 2008.
She decided to adopt from Malawi. The country's High Court initially approved the adoption of Chifundo "Mercy" James; however, the application was rejected
because Madonna was not a resident of the country. Madonna appealed, and on June 12, 2009, the Supreme Court of Malawi granted Madonna the right to adopt Mercy
James. She also released Celebration, her third greatest-hits album and final release with Warner. It contained the new songs "Celebration" and "Revolver" along
with 34 hits spanning her career. Celebration reached number one in the UK, tying her with Elvis Presley as the solo act with most number one albums in the
British chart history.
</item 29>

<item 30>
Head of Christ
The Head of Christ, also called the Sallman Head, is a 1940 portrait painting of Jesus of Nazareth by American artist Warner Sallman (1892–1968). As an
extraordinarily successful work of Christian popular devotional art, it had been reproduced over half a billion times worldwide by the end of the 20th century.
Enlarged copies of the work have been made for churches, and small pocket or wallet-sized prayer cards bearing the image have been mass-produced for private
devotional use. The painting is said to have "become the basis for [the] visualization of Jesus" for "hundreds of millions" of people.
</item 30>

<item 31>
Buckingham Palace
When paying a state visit to Britain, foreign heads of state are usually entertained by the Queen at Buckingham Palace. They are allocated a large suite of
rooms known as the Belgian Suite, situated at the foot of the Minister's Staircase, on the ground floor of the north-facing Garden Wing. The rooms of the suite
are linked by narrow corridors, one of them is given extra height and perspective by saucer domes designed by Nash in the style of Soane. A second corridor in
the suite has Gothic influenced cross over vaulting. The Belgian Rooms themselves were decorated in their present style and named after Prince Albert's uncle
Léopold I, first King of the Belgians. In 1936, the suite briefly became the private apartments of the palace when they were occupied by King Edward VIII.
</item 31>

<item 32>
Madonna of the Small Trees
The Madonna of the Small Trees (Italian: "Madonna degli Alberetti") is an oil on panel painting by Italian Renaissance artist Giovanni Bellini, executed in
1487. It is housed in the Gallerie dell'Accademia in Venice.
</item 32>

<item 33>
Bartolini Salimbeni Annunciation
The Bartolini Salimbeni Annunciation (Italian: "Annunciazione Bartolini Salimbeni") is a painting by the Italian Gothic painter Lorenzo Monaco, completed just
before his death (1420–1424) and housed in the Bartolini Salimbeni Chapel of the church of Santa Trinita, Florence, Italy.
</item 33>

<item 34>
Psalter of Saint Louis
The Paris Psalter of St. Louis (Bibliothèque nationale de France MS Latin 10525) was made for Louis sometime between the death of his mother Blanche of Castile
in 1253 and his death in 1270. Done in the elaborate Rayonnant style and richly gilded, the manuscript contains 78 miniatures of Old Testament scenes starting
at the story of Cain and Abel and ending with the coronation of Saul, a calendar of feast days, prayers and the 150 psalms. The psalter is in excellent
condition and considered a relic of Louis IX, who was canonized in 1297.
</item 34>

<item 35>
Venus with a Mirror
Venus with a Mirror (about 1555) is a painting by Titian, now in the National Gallery of Art in Washington, DC, and it is considered to be one of the
collection's highlights.
</item 35>

<item 36>
Red
The painters of the early Renaissance used two traditional lake pigments, made from mixing dye with either chalk or alum, kermes lake, made from kermes insects,
and madder lake, made from the rubia tinctorum plant. With the arrival of cochineal, they had a third, carmine, which made a very fine crimson, though it had a
tendency to change color if not used carefully. It was used by almost all the great painters of the 15th and 16th centuries, including Rembrandt, Vermeer,
Rubens, Anthony van Dyck, Diego Velázquez and Tintoretto. Later it was used by Thomas Gainsborough, Seurat and J.M.W. Turner.
</item 36>

<item 37>
Art Annex
The Art Annex is a historic building on the campus of the University of New Mexico in Albuquerque, New Mexico. Built in 1926, it originally served as the
university's library. The building was designed by Trost & Trost and Elson H. Norris and features a Mayan-influenced hybrid form of Pueblo Revival architecture.
It was listed in the New Mexico State Register of Cultural Properties in 1975 and the National Register of Historic Places in 1988.
</item 37>

<item 38>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 38>

<item 39>
Annunciation of Cortona
The Annunciation of Cortona is a panel-painting altarpiece or retable by Fra Angelico: once housed in the Church of Gesù of Cortona, it is now held at the Museo
Diocesano in Cortona.
</item 39>

<item 40>
Archivio di Nuova Scrittura
The Archivio di Nuova Scrittura ("Archive of New Writing", "ANS") is a cultural association founded in 1988 in Milan, Italy by art collector Paolo Della Grazia.
The archive preserves a large artistic and documentary heritage about any form of artistic expression featuring the use of both the word and the sign. Born from
the encounter between Della Grazia and artist Ugo Carrega, in the 1990s the ANS became the main Italian research center on visual poetry, organizing
exhibitions, meetings and other cultural events. In 1998 the Archivio di Nuova Scrittura was deposited in part at the Mart in Rovereto (library, archives and
some artworks) and in part at the Museion in Bozen (artworks only). The artwork section of the ANS includes about 1,600 works by international artists at Mart
and about 2,000 at Museion. The ANS archives preserve, apart from the internal archive of the association (ANS fonds), the Fraccaro-Carrega fonds, containing
the papers of collector Marco Fraccaro and visual poet Ugo Carrega.
</item 40>

<item 41>
The Last Sleep of Arthur in Avalon
The Last Sleep of Arthur in Avalon is a painting by Edward Burne-Jones, started in 1881. The massive painting measures 279 cm × 650 cm, and is widely considered
to be Burne-Jones's "magnum opus".
</item 41>

<item 42>
San Angelo Museum of Fine Arts
The San Angelo Museum of Fine Arts is an art museum serving 14 counties located in San Angelo, Texas. The museum features a growing permanent collection and is
home to traveling exhibitions. In addition, it features a research library, an education wing, a rooftop sculpture collection, and community meeting space.
</item 42>

<item 43>
San Francesco al Prato Resurrection
The San Francesco al Prato Resurrection is a painting by the Italian Renaissance painter Pietro Perugino, dating to c. 1499. It is housed in the Pinacoteca
Vaticana, Rome.
</item 43>

<item 44>
Crucifixion (Titian)
The Crucifixion is a life sized painting by the Venetian artist Titian, completed in 1558 and presently hanging in the sanctuary of the church of San Domenico,
Ancona. Jesus Christ is shown crucified, with Saint Mary and Saint John standing either side of the cross in the "Stabat Mater" tradition. The kneeling figure
is of Saint Dominic. The canvas was completed during Titian's fifth decade of painting, and is one of the works marking a shift toward his extensive exploration
of tragedy and human suffering.
</item 44>

<item 45>
Scene in the Northwest: Portrait of John Henry Lefroy
Scene in the Northwest: Portrait of John Henry Lefroy, also known as The Surveyor, is a painting by Paul Kane circa 1845. It sold at auction in 2002 for C$5.1
million, making it the most expensive Canadian painting ever sold at that time. It was purchased by media magnate Ken Thomson, who donated it to the Art Gallery
of Ontario. The painting depicts British explorer John Henry Lefroy on his successful expedition to map the Magnetic North Pole.
</item 45>

<item 46>
Found Drowned
Found Drowned is an oil painting by George Frederic Watts, c. 1850, inspired by Thomas Hood's 1844 poem "The Bridge of Sighs".
</item 46>

<item 47>
Ansidei Madonna
Both the main painting, ""Ansidei Madonna"", and the predella ""Saint John the Baptist Preaching"", are located at the National Gallery in London.
</item 47>

<item 48>
History of the Rosary
From the 16th to the early 20th century, the structure of the rosary remained essentially unchanged. There were 15 mysteries, one for each of the 15 decades. In
the 20th century the addition of the Fatima Prayer to the end of each decade became popular. After Vatican Council II, Msgr. Annibale Bugnini, architect of the
liturgical reform, proposed further changes to the structure of the Rosary, but Pope Paul VI refused to implement the proposal on the grounds that changing such
a well - established and popular devotion would unsettle the piety of the faithful and show a lack of reverence for an ancient practice. There were thus no
other changes until 2002 when John Paul II instituted five new Luminous Mysteries. In the 17th century, the Rosary began to appear as an element in key pieces
of Roman Catholic Marian art. Key examples include Murrillo's Madonna with the Rosary at the Museo del Prado in Spain, and the statue of Madonna with Rosary at
the church of San Nazaro Maggiore in Milan.
</item 48>

<item 49>
Museum of Ukrainian folk art
The National Folk Decorative Art Museum is one of the largest art museums in Ukraine. It is located on the grounds of the Kiev Pechersk Lavra and is housed in
the former Metropolitan's residence and the adjacent Annunciation
</item 49>

<item 50>
The Worship of Venus
The Worship of Venus is an oil on canvas painting by the Italian artist Titian completed between 1518–1519, housed at the Museo del Prado in Madrid, Spain. It
describes a Roman rite of worship conducted in honour of the goddess Venus each 1 April. On this occasion, women would make offerings to representations of the
goddess so as to cleanse "every blemish on their bodies".
</item 50>

<item 51>
Pasadena Society of Artists
The Pasadena Society of Artists, founded in 1925, is one of the longest-running, nonprofit arts organizations in the state of California, USA.
</item 51>

<item 52>
Portrait of Lavinia Vecellio
Portrait of Lavinia Vecellio is a c.1545 portrait by Tiziano Vecellio (Titian) of his daughter Lavinia. This oil on wood painting is held in the Museo di
Capodimonte, Naples.
</item 52>

<item 53>
National Gallery of Art
The National Gallery of Art, and its attached Sculpture Garden, is a national art museum in Washington, D.C., located on the National Mall, between 3rd and 9th
Streets, at Constitution Avenue NW. Open to the public and free of charge, the museum was privately established in 1937 for the American people by a joint
resolution of the United States Congress. Andrew W. Mellon donated a substantial art collection and funds for construction. The core collection includes major
works of art donated by Paul Mellon, Ailsa Mellon Bruce, Lessing J. Rosenwald, Samuel Henry Kress, Rush Harrison Kress, Peter Arrell Browne Widener, Joseph E.
Widener, and Chester Dale. The Gallery's collection of paintings, drawings, prints, photographs, sculpture, medals, and decorative arts traces the development
of Western Art from the Middle Ages to the present, including the only painting by Leonardo da Vinci in the Americas and the largest mobile created by Alexander
Calder.
</item 53>

<item 54>
Portrait of Greta Moll
Portrait of Greta Moll is a painting by Henri Matisse from 1908. It is part of the National Gallery collection and is on display at the National Gallery in
London.
</item 54>

<item 55>
A Winter Scene with Skaters near a Castle
A Winter Scene with Skaters near a Castle is an oil-on-oak painting undertaken between 1608 and 1609 by the Dutch artist Hendrick Avercamp.
</item 55>

<item 56>
Mosaic
In the small shrine of San Vittore in ciel d'oro, now a chapel of Sant'Ambrogio, every surface is covered with mosaics from the second half of the 5th century.
Saint Victor is depicted in the center of the golden dome, while figures of saints are shown on the walls before a blue background. The low spandrels give space
for the symbols of the four Evangelists.
</item 56>

<item 57>
Autumn Leaves (painting)
Autumn Leaves (1856) is a painting by John Everett Millais exhibited at the Royal Academy in 1856. It was described by the critic John Ruskin as "the first
instance of a perfectly painted twilight." Millais' wife Effie wrote that he had intended to create a picture that was "full of beauty and without a subject".
</item 57>

<item 58>
Clara Peeters
Clara Peeters (fl. 1607–1621) was a still-life painter who came from Antwerp and trained in the tradition of Flemish Baroque painting, but probably made her
career mostly in the new Dutch Republic, as part of Dutch Golden Age painting. Many aspects of her life and work remain very unclear, especially outside the
period 1607 to 1621 from which period dated paintings are known. As Seymour Slive puts it "Not a single uncontested document has surfaced about her life but
there is reason to believe she was active in both Flanders and Holland."
</item 58>

<item 59>
Martelli Annunciation
The Annunciation is a painting by Fra Filippo Lippi hung in the Martelli Chapel in the left transept of the Basilica di San Lorenzo, Florence, Italy. There are
several paintings by Lippi of this same name.
</item 59>

<item 60>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 60>

<item 61>
Mosaic
Later fresco replaced the more labor-intensive technique of mosaic in Western-Europe, although mosaics were sometimes used as decoration on medieval cathedrals.
The Royal Basilica of the Hungarian kings in Székesfehérvár (Alba Regia) had a mosaic decoration in the apse. It was probably a work of Venetian or Ravennese
craftsmen, executed in the first decades of the 11th century. The mosaic was almost totally destroyed together with the basilica in the 17th century. The Golden
Gate of the St. Vitus Cathedral in Prague got its name from the golden 14th-century mosaic of the Last Judgement above the portal. It was executed by Venetian
craftsmen.
</item 61>

<item 62>
North Carolina
In Raleigh many tourists visit the Capital, African American Cultural Complex, Contemporary Art Museum of Raleigh, Gregg Museum of Art & Design at NCSU, Haywood
Hall House & Gardens, Marbles Kids Museum, North Carolina Museum of Art, North Carolina Museum of History, North Carolina Museum of Natural Sciences, North
Carolina Sports Hall of Fame, Raleigh City Museum, J. C. Raulston Arboretum, Joel Lane House, Mordecai House, Montfort Hall, and the Pope House Museum. The
Carolina Hurricanes NHL hockey team is also located in the city.
</item 62>

<item 63>
Rondanini Pietà
The Rondanini Pietà is a marble sculpture that Michelangelo worked on from 1552 until the last days of his life, in 1564. Several sources indicate that there
were actually three versions, with this one being the last. The name Rondanini refers to the fact that the sculpture stood for centuries in the courtyard at the
Palazzo Rondanini in Rome. Certain sources point out that biographer Giorgio Vasari had referred to this Pietà in 1550, suggesting that the first version may
already have been underway at that time. The work is now in the Museum of Rondanini Pietà of Sforza Castle in Milan.
</item 63>

<item 64>
Gorleston Psalter
The Gorleston Psalter (British Library Manuscript Additional 49622) is a 14th-century manuscript notable for containing early music instruction and for its
humorous marginalia.
</item 64>

<item 65>
Tjaarke Maas
Tjaarke Maas started to paint since her early childhood, in Tasmania, Australia, where her family had immigrated from the Netherlands. At the age of 17 she came
back to Europe and went to Willem de Kooning Academy in Rotterdam, and later continued her studies in New York, where she was introduced to the art of icon
painting. The Russian sacred art, literature and philosophy greatly influenced Maas' life and work.
</item 65>

<item 66>
Allegory of Industry
Allegory of Industry is a tondo painted by Francisco de Goya (c. 1805) which was one of the four paintings from a series of allegories about scientific and
economic progress (including the Allegory of Agriculture, Commerce, and Science, the latter of which has been lost), which decorated a waiting room of the
residence of Manuel Godoy, Prime Minister of Spain during the reign of Charles IV. Since 1932, the picture has been in the Museo del Prado.
</item 66>

<item 67>
Mantua Cathedral
Mantua Cathedral () in Mantua, Lombardy, northern Italy, is a Roman Catholic cathedral dedicated to Saint Peter. It is the seat of the Bishop of Mantua.
</item 67>

<item 68>
Alma Mater (Illinois sculpture)
The Alma Mater is a bronze statue by sculptor Lorado Taft, a beloved symbol of the University of Illinois at Urbana-Champaign. The 10,000-pound statue depicts a
mother-figure wearing academic robes and flanked by two attendant figures representing "Learning" and "Labor", after the University's motto "Learning and
Labor." Sited at the corner of Green and Wright Streets at the heart of the campus, the statue is an iconic figure for the university and a popular backdrop for
student graduation photos. It is appreciated for its romantic, heraldic overtones and warmth of pose. The statue was removed from its site at the entrance to
the university for restoration in 2012 and was returned to its site in the spring of 2014.
</item 68>

<item 69>
Annunciation with St. Margaret and St. Ansanus
The Annunciation with St. Margaret and St. Ansanus is a painting by the Italian Gothic artists Simone Martini and Lippo Memmi, now housed in the Uffizi Gallery
in Florence, Italy. It is a wooden triptych painted in tempera and gold, with a central panel having double size. Considered Martini's masterwork and one of the
most outstanding works of Gothic painting, the work was originally painted for a side altar in the Siena Cathedral.
</item 69>

<item 70>
Triptych of the Annunciation
Triptych of the Annunciation is a 1483 triptych by the Flemish artist known only as the Master of the Legend of Saint Ursula, located in the Indianapolis Museum
of Art, which is in Indianapolis, Indiana. It depicts the Annunciation on the central panel, while the surrounding panels and the outside of the wings are
covered in various pairs of male saints.
</item 70>

<item 71>
The Feast in the House of Levi
The Feast in the House of Levi or Christ in the House of Levi is a 1573 painting by Italian painter Paolo Veronese and one of the largest canvases of the 16th
century, measuring . It is now in the Gallerie dell'Accademia in Venice. It was painted by Veronese for the rear wall of the refectory of the Basilica di Santi
Giovanni e Paolo, a Dominican friary, as a "Last Supper", to replace an earlier work by Titian destroyed in the fire of 1571.
</item 71>

<item 72>
The Entombment (Titian, 1559)
The Entombment is a 1559 painting by Titian, commissioned by Philip II of Spain. In this painting, Tizian uses the mature style characterized by the use of
broad brushwork and brilliant colours. The figure holding Christ body is Nicodemus, the Jewish elder that secretly visited Jesus at night to learn about his
teachings. The figure of Nicodemus bears the traits of the artist himself. This could have been inspired by Michelangelo's idea in his unfinished Pietà from
1550, depicting himself as Nicodemus, supporting the body of Christ displayed in the Cathedral in Florence. The stone sarcophagus where Christ body is placed is
decorated with depictions of Cain and Abel and the Sacrifice of Isaac - themes that according to the Christian faith predicted the sacrifice of Jesus.
</item 72>

<item 73>
Flora (Titian)
Flora is an oil painting by Italian late Renaissance painter Titian, dated to around 1515 and now held at the Uffizi Gallery in Florence.
</item 73>

<item 74>
Madonna (entertainer)
Madonna's Italian-Catholic background and her relationship with her parents are reflected in the album Like a Prayer. It was an evocation of the impact religion
had on her career. Her video for the title track contains Catholic symbolism, such as the stigmata. During The Virgin Tour, she wore a rosary and prayed with it
in the music video for "La Isla Bonita". The "Open Your Heart" video sees her boss scolding her in the Italian language. On the Who's That Girl World Tour, she
dedicated the song "Papa Don't Preach" to Pope John Paul II.
</item 74>

<item 75>
Georgia O'Keeffe
Georgia Totto O'Keeffe (November 15, 1887 -- March 6, 1986) was an American artist. She was best known for her paintings of enlarged flowers, New York
skyscrapers, and New Mexico landscapes. O'Keeffe has been recognized as the ``Mother of American modernism ''.
</item 75>

<item 76>
A Distinguished Member of the Humane Society
A Distinguished Member of the Humane Society is an 1831 oil on canvas work by English painter Sir Edwin Henry Landseer depicting a Newfoundland dog. The
original was damaged in a flood whilst on loan to the Tate Gallery in 1928, and was returned to public view for the first time in 50 years after it was restored
in 2009.
</item 76>

<item 77>
Twelve Days of Christmas
Twelve Days of Christmas The Adoration of the Magi. Fresco in the Lower Church of the Basilica of San Francesco d'Assisi in Assisi, Italy Observed by Christians
Type Christian Observances Varies by denomination, culture, and nation Date 25 December -- 5 January, inclusive Frequency annual Related to Christmas Day,
Christmastide, Twelfth Night, Epiphany, and Epiphanytide
</item 77>

<item 78>
The Crucifixion of St Julia
The Crucifixion of St Julia is a triptych by the Dutch painter Hieronymus Bosch. Like many Bosch paintings, the date of this work was long disputed, until
dendochronologic analysis assigned it to around 1497. It is housed at the Palazzo Ducale in Venice.
</item 78>

<item 79>
The Allegory of Faith
The Allegory of Faith, also known as Allegory of the Catholic Faith, is a painting created by Dutch artist Johannes Vermeer in about 1670–72. The painting is
currently located at the Metropolitan Museum of Art in New York, and has been since 1931.
</item 79>

<item 80>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 80>

<item 81>
Allegory of Isabella d'Este's Coronation
The Allegory of Isabella d'Este's Coronation is a painting by the Italian Renaissance painter Lorenzo Costa the Elder, dating to about 1505-1506. It is
displayed in the Louvre Museum of Paris, France.
</item 81>

<item 82>
Mary, mother of Jesus
Mary is also depicted as being present among the women at the crucifixion during the crucifixion standing near "the disciple whom Jesus loved" along with Mary
of Clopas and Mary Magdalene,[Jn 19:25-26] to which list Matthew 27:56 adds "the mother of the sons of Zebedee", presumably the Salome mentioned in Mark 15:40.
This representation is called a Stabat Mater. While not recorded in the Gospel accounts, Mary cradling the dead body of her son is a common motif in art, called
a "pietà" or "pity".
</item 82>

<item 83>
Statue of Pope Clement X
The Statue of Pope Clement X is one of the final sculptural works executed by the Italian artist Gian Lorenzo Bernini. It depicts Pope Clement X in the act of
benediction, and is housed in the Galleria Nazionale d'Arte Antica in the Palazzo Barberini, Rome.
</item 83>

<item 84>
Guido Maus
Guido Maus (born 5 November 1964, Malmedy) is a Belgian-born gallery owner, gallerist, curator, and long-time collector of contemporary art currently living and
working in Birmingham, Alabama.
</item 84>

<item 85>
Lorenzo Costa the Younger
Lorenzo Costa the Younger (1537–1583) was an Italian painter of the Renaissance period, active in his native city of Mantua.
</item 85>

<item 86>
The Martyrdom of Saint Lawrence (Titian)
The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned
a second version in 1567 for the basilica at El Escorial.
</item 86>

<item 87>
Marsuppini Coronation
The Marsuppini Coronation is a painting of the Coronation of the Virgin by the Italian Renaissance painter Filippo Lippi, dating to after 1444. It is in the
Pinacoteca Vaticana, Rome.
</item 87>

<item 88>
Gagosian Gallery
Gagosian is a contemporary art gallery owned and directed by Larry Gagosian. The gallery exhibits some of the most influential artists of the 20th and 21st
centuries. There are 16 gallery spaces: five in New York; three in London; two in Paris; one each in Basel, Beverly Hills, San Francisco, Rome, Athens, Geneva
and Hong Kong.
</item 88>

<item 89>
Giovanni Pisano
Born in Pisa, Giovanni Pisano was the son of the famous sculptor Nicola Pisano. He received his training in the workshop of his father and in 1265–1268 he
worked with his father on the pulpit in Siena Cathedral. His next major work with his father was the fountain "Fontana Maggiore" in Perugia (completed 1278).
Nicola Pisano is thought to have died either around 1278 or in 1284 when Giovanni took up residence in Siena. These first works were made in Nicola's style and
it is difficult to separate the contributions of the two artists. However the "Madonna with Child" can be attributed with certainty to Giovanni, showing a new
style with a certain familiarity between Mother and Child.
</item 89>

<item 90>
Nicholas Carriger Estate
The Nicholas Carriger Estate (16-acre) is a collection of buildings located in Sonoma, California, United States. The estate consists of three buildings: the
main house built in 1847, a small house, which is a replica of the main house, built in 1860, and a winery, built in 1875. The main house and the Little
Carriger house fall in the architectural Greek revival style. There also is a locally quarried "candy rock" stone small building next to the main house that may
have been used as an ice house. The everflowing Yulupa Spring, which supplied water to the houses and is still flowing, is a short walk along a hillside pathway
from the main house. In 1979 the estate was designated a California Historical Landmark, and in 2001, it was added to the National Register of Historic Places.
</item 90>

<item 91>
Nassau Valley Vineyards
Nassau Valley Vineyards was the first winery in the state of Delaware in the United States, and is currently the largest in the state. When jazz singer Peggy
Raley decided to open a winery in Delaware, she first had to get the local state legislature to pass a law allowing wineries in the state. By 1991 she drafted
the necessary legislation, and she obtained a license and opened the vineyard in 1993. Until October 2007, when Pizzadili Winery opened, it was the first and
only winery in the state. There are eight acres of property at the site, and it caters to the beach-bound tourist traffic in the area.
</item 91>

<item 92>
The Vision of Constantine (Bernini)
The Vision of Constantine is an equestrian sculpture by the Italian artist Gian Lorenzo Bernini, located in the Scala Regia by St. Peter's Basilica in Vatican
City. Originally commissioned as a free standing work of art within St. Peter's itself, the sculpture was finally unveiled in 1670 as an integral part of the
Scala Regia - Bernini's redesigned stairway between St. Peter's Basilica and the Vatican Palace. Unlike other large works by Bernini, art historians have
suggested that this work was almost entirely undertaken by him - no other sculptors have been recorded as receiving payment. Bernini's overall fee was 7,000
Roman scudi.
</item 92>

<item 93>
The Punishment of Tythus
The Punishment of Tythus is a mythological painting by Titian dating to 1549 and now in the Museo del Prado. It shows the punishment of the giant Tityos from
Greek mythology.
</item 93>

<item 94>
Balbi Holy Conversation
Balbi Holy Conversation (, also known as Titian Madonna and Child with Sts Catherine and Dominic and a Donor) is an oil painting by the Italian late Renaissance
painter Titian, dated to around 1513, and now held at the Fondazione Magnani-Rocca in Traversetolo, near Parma, northern Italy.
</item 94>

<item 95>
Woman with a Lute
Woman with a Lute, also known as Woman with a Lute Near a Window, is a painting created about 1662–1663 by Dutch painter Johannes Vermeer and now at the
Metropolitan Museum of Art in New York.
</item 95>

<item 96>
Post-painterly abstraction
Post-painterly abstraction is a term created by art critic Clement Greenberg as the title for an exhibit he curated for the Los Angeles County Museum of Art in
1964, which subsequently travelled to the Walker Art Center and the Art Gallery of Toronto.
</item 96>

<item 97>
Ecce Ancilla Domini
Ecce Ancilla Domini (Latin: "Behold the handmaiden of the Lord"), or The Annunciation, is an oil painting by the English artist Dante Gabriel Rossetti, first
painted in 1850 and now in Tate Britain in London. The Latin title is a quotation from the Vulgate text of the first chapter of the Gospel of Saint Luke,
describing the Annunciation, where Mary accepts the message brought to her by the Angel Gabriel that she would give birth to a child (Jesus) by God.
</item 97>

<item 98>
Landesmuseum Württemberg
The museum's main location is the Old Castle in Stuttgart. The nearby granary and the cellar of the New Castle also contain parts of the collections as well as
Waldenbuch Castle outside of Stuttgart.
</item 98>

<item 99>
The Bacchanal of the Andrians
The Bacchanal of the Andrians is an oil painting by Titian. It is signed ".[aciebat]" and is dated to 1523–1526.
</item 99>

<item 100>
Last Supper (del Castagno)
The Last Supper (1445–1450) is a fresco by the Italian Renaissance artist Andrea del Castagno, located in the refectory of the convent of Sant'Apollonia, now
the "Museo di Cenacolo di Sant'Apollonia", and accessed through a door on Via Ventisette Aprile at the corner with Santa Reparata, in Florence, region of
Tuscany. The painting depicts Jesus and the Apostles during the Last Supper, with Judas, unlike all the other apostles, sitting separately on the near side of
the table, as is common in depictions of the Last Supper in Christian art.
</item 100>
=== END ITEM id=b89e302f57a85758 ===

=== ITEM id=f88d158b85fb4508 ===
Gold sentences and facts:
Sentence 0: Narraguagus Jr/Sr High School is a regional secondary school in Harrington, Maine providing education to the communities of Addison, Cherryfield, Columbia, Columbia Falls, Harrington, and Milbridge. The school is operated by Maine School Administrative District 37 and is named for the Narraguagus River, which flows through the towns of Cherryfield and Milbridge.
  Fact 0.0: Narraguagus Jr/Sr High School is a regional secondary school in Harrington, Maine.
  Fact 0.1: Narraguagus Jr/Sr High School provides education to the communities of Addison, Cherryfield, Columbia, Columbia Falls, Harrington, and Milbridge.
  Fact 0.2: Narraguagus Jr/Sr High School is operated by Maine School Administrative District 37.
  Fact 0.3: Narraguagus Jr/Sr High School is named for the Narraguagus River.
  Fact 0.4: The Narraguagus River flows through the towns of Cherryfield and Milbridge.
Sentence 1: Alcohol may be sold between the hours of 5am and 1am each day of the week. On New Year's Day, alcohol may be sold until 2 a.m.
  Fact 1.0: Alcohol may be sold between the hours of 5am and 1am each day of the week.
  Fact 1.1: On New Year's Day, alcohol may be sold until 2 a.m.

Retrieved items:
<item 1>
Mount View High School (Maine)
Mount View High School is a public high school located in Thorndike, Maine, United States. The school is a part of Maine School Administrative District 3, and
serves students from the towns of Brooks, Freedom, Jackson, Knox, Liberty, Monroe, Montville, Thorndike, Troy, Unity and Waldo.
</item 1>

<item 2>
Ashland Community High School
Ashland Community High School was located in Ashland, Maine, USA. It was part of Maine School Administrative District 32, or MSAD 32, which serves Ashland,
Garfield Plantation, Masardis, Oxbow, Portage Lake and Sheridan, Maine. There was a student population of 200 in school grades 7–12, with eighteen faculty
members as well as administrators, a counselor and three support personnel. The school had achieved accredited status with the New England Association of
Schools and Colleges.
</item 2>

<item 3>
Alcohol law
Alcohol laws are laws in relation to the manufacture, use, influence and sale of alcohol (also known formally as ethanol) or alcoholic beverages that contains
ethanol. The United States defines an alcoholic beverage as, ``any beverage in liquid form which contains not less than one - half of one percent of alcohol by
volume '', but this definition varies internationally. These laws can restrict those who can produce alcohol, those who can buy it, where one can buy it, or
even prohibit the use and sale of alcohol entirel
</item 3>

<item 4>
Legal drinking age
The minimum age to purchase and consume varies, but the most common age is 18 years. However, in North America the age limits varies between 18 and 21 years of
age. Throughout the United States the minimum legal age to purchase any alcoholic beverage from a shop, supermarket, liquor store, bar, club or any other
licensed premises is 21 years of age. In Canada each province can decide which minimum age limit is to be set to buy or consume alcohol. Most provinces have a
minimum age of 19 years, while Alberta, Manitoba and Quebec have set a minimum age of 18 years. In South America all countries have set a minimum purchase age
of 18 years, except for Guyana where minors aged 16 or 17 may consume a glass of beer, wine or cider in a restaurant provided they buy a meal, and Paraguay the
only country with a minimum legal purchase and drinking age of 20 years.
</item 4>

<item 5>
Alcohol laws of Maine
Alcohol may be sold between the hours of 5am and 1am each day of the week. On New Year's Day, alcohol may be sold until 2 a.m.
</item 5>

<item 6>
Narraguagus Jr/Sr High School
Narraguagus Jr/Sr High School is a regional secondary school in Harrington, Maine providing education to the communities of Addison, Cherryfield, Columbia,
Columbia Falls, Harrington, and Milbridge. The school is operated by Maine School Administrative District 37 and is named for the Narraguagus River, which flows
through the towns of Cherryfield and Milbridge.
</item 6>

<item 7>
Early College High School (Salem, Oregon)
Early College High School is a high school in Salem, Oregon, United States that allows high school students to pursue college education early, similar to dual
enrollment programs. When the students begin their junior year they enter cohort 2, which means that they are starting half college classes and half high school
classes. By the time the student is in their senior year they are expected to be in cohort 3 (taking all college classes). Early College High School is located
on the campus of Chemeketa Community College.
</item 7>

<item 8>
Alcohol laws of Kansas
In response to the National Minimum Drinking Age Act in 1984, which reduced by 10% the federal highway funding of any state which did not have a minimum
drinking age of 21, the Kansas Legislature raised the drinking age from 18 to 21, effective January 1, 1985. Previously, the drinking age for CMB was 18.
Persons under 21 are prohibited from purchasing or possessing any type of alcohol, from consuming alcohol for anything other than religious or prescribed
medicinal purposes, or from having a blood alcohol level of more than. 02%. There is exception for parents wishing to provide their own child CMB under K.S.A.
41 - 727 (e).
</item 8>

<item 9>
Alcohol laws of New York
In response to the National Minimum Drinking Age Act in 1984, which reduced by up to 10% the federal highway funding of any state which did not have a minimum
purchasing age of 21, the New York Legislature raised the drinking age from 19 to 21, effective December 1, 1985. (The drinking age had been 18 for many years
before the first raise in 1982, to 19.) Persons under 21 are prohibited from purchasing alcohol or possessing alcohol with the intent to consume, unless the
alcohol was given to that person by their parent or legal guardian. There is no law prohibiting where people under 21 may possess or consume alcohol that was
given to them by their parents. Persons under 21 are prohibited from having a blood alcohol level of 0.02% or higher while driving.
</item 9>

<item 10>
Indian River Charter High School
Founded in 1998, Indian River Charter High School enrolls 750 students in grades 9 through 12. Located next door to Indian River State College’s Mueller Campus,
students are encouraged to participate in dual enrollment. IRCHS has regularly rated an “A” or “B” school by Florida’s School Rating System and has been the
highest rated high school in Indian River County for the past ten years. Students shoulder a great deal of responsibility within the school environment, from
the open campus, to Homebase expectations, and participation in community projects such as cultural events, government meetings, and volunteer activities. Each
student is expected to follow a seven point behavior contract in order to remain a student at IRCHS. All students, staff and board members are required to
submit to random drug testing in order to remain in the school.
</item 10>
=== END ITEM id=f88d158b85fb4508 ===

=== ITEM id=ff0acfa4743ff00b ===
Gold sentences and facts:
Sentence 0: State of Maine État de Maine (French) Flag Seal Nickname (s): ``The Pine Tree State ''`` Vacationland'' Motto (s): ``Dirigo ''(Latin for`` I lead'', ``I guide '', or`` I direct'') State song (s): ``State of Maine Song ''Official language None Spoken languages English: 92% French: 5% Other: ≤ 3% Demonym Mainer Capital Augusta Largest city Portland Largest metro Greater Portland Area Ranked 39th Total 35,385 sq mi (91,646 km) Width 210 miles (338 km) Length 320 miles (515 km)% water 13.5 Latitude 42 ° 58 ′ N to 47 ° 28 ′ N Longitude 66 ° 57 ′ W to 71 ° 5 ′ W Population Ranked 42nd Total 1,335,907 (2017 est.) Density 43.0 / sq mi (16.6 / km) Ranked 38th Median household income $50,756 (40th) Elevation Highest point Mount Katahdin 5,270 ft (1606.4 m) Mean 600 ft (180 m) Lowest point Atlantic Ocean Sea level Before statehood District of Maine (Massachusetts) Admission to Union March 15, 1820 (23rd) Governor Paul LePage (R) President of the Senate Michael Thibodeau (R) Legislature Maine Legislature Upper house Senate Lower house House of Representatives U.S. Senators Susan Collins (R) Angus King (I) U.S. House delegation Chellie Pingree (D) Bruce Poliquin (R) (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - ME Abbreviations ME, Me. Website www.maine.gov
  Fact 0.0: The State of Maine's nicknames are 'The Pine Tree State' and 'Vacationland'.
  Fact 0.1: The motto of the State of Maine is 'Dirigo' (Latin for 'I lead', 'I guide', or 'I direct').
  Fact 0.2: The State of Maine has a state song called 'State of Maine Song'.
  Fact 0.3: The State of Maine has no official language.
  Fact 0.4: The spoken languages of the State of Maine are English (92%), French (5%), and other (3% or less).
  Fact 0.5: The demonym of the State of Maine is Mainer.
  Fact 0.6: The capital of the State of Maine is Augusta.
  Fact 0.7: The largest city of the State of Maine is Portland.
  Fact 0.8: The largest metro area of the State of Maine is the Greater Portland Area.
  Fact 0.9: The State of Maine is ranked 39th in total area, at 35,385 sq mi (91,646 km).
  Fact 0.10: The State of Maine is 210 miles (338 km) wide.
  Fact 0.11: The State of Maine is 320 miles (515 km) long.
  Fact 0.12: Water covers 13.5% of the State of Maine.
  Fact 0.13: The State of Maine lies between latitudes 42°58′N and 47°28′N.
  Fact 0.14: The State of Maine lies between longitudes 66°57′W and 71°5′W.
  Fact 0.15: The State of Maine is ranked 42nd in population, with a total of 1,335,907 (2017 est.).
  Fact 0.16: The population density of the State of Maine is 43.0 per sq mi (16.6 per km), ranked 38th.
  Fact 0.17: The median household income of the State of Maine is $50,756, ranked 40th.
  Fact 0.18: The highest point in the State of Maine is Mount Katahdin, at 5,270 ft (1606.4 m).
  Fact 0.19: The mean elevation of the State of Maine is 600 ft (180 m).
  Fact 0.20: The lowest point in the State of Maine is the Atlantic Ocean at sea level.
  Fact 0.21: Before statehood, Maine was the District of Maine (Massachusetts).
  Fact 0.22: The State of Maine was admitted to the Union on March 15, 1820, as the 23rd state.
  Fact 0.23: The governor of the State of Maine is Paul LePage (R).
  Fact 0.24: The President of the Maine Senate is Michael Thibodeau (R).
  Fact 0.25: The Maine Legislature has an upper house, the Senate, and a lower house, the House of Representatives.
  Fact 0.26: The U.S. Senators from Maine are Susan Collins (R) and Angus King (I).
  Fact 0.27: The U.S. House delegation from Maine includes Chellie Pingree (D) and Bruce Poliquin (R).
  Fact 0.28: The State of Maine is in the Eastern time zone, UTC −5 / −4.
  Fact 0.29: The ISO 3166 code for the State of Maine is US-ME.
  Fact 0.30: The abbreviations for the State of Maine are ME and Me.
  Fact 0.31: The website for the State of Maine is www.maine.gov.
Sentence 1: The plot follows the Christmas holiday misadventures of the Stone family in a small New England town when the eldest son, played by Mulroney, brings his uptight girlfriend (played by Parker) home with the intention of proposing to her with a cherished heirloom ring. Overwhelmed by the hostile reception, she begs her sister to join her for emotional support, triggering further complications.
  Fact 1.0: The plot follows the Christmas holiday misadventures of the Stone family in a small New England town.
  Fact 1.1: In the plot, the eldest son, played by Mulroney, brings his uptight girlfriend (played by Parker) home with the intention of proposing to her with a cherished heirloom ring.
  Fact 1.2: The girlfriend is overwhelmed by the hostile reception.
  Fact 1.3: The girlfriend begs her sister to join her for emotional support.
  Fact 1.4: The sister joining the girlfriend triggers further complications.
Sentence 2: The states of New England have a combined area of 71,991.8 square miles (186,458 km), making the region slightly larger than the state of Washington and larger than England. Maine alone constitutes nearly one - half of the total area of New England, yet is only the 39th - largest state, slightly smaller than Indiana. The remaining states are among the smallest in the U.S., including the smallest state -- Rhode Island.
  Fact 2.0: The states of New England have a combined area of 71,991.8 square miles (186,458 km).
  Fact 2.1: New England is slightly larger than the state of Washington.
  Fact 2.2: New England is larger than England.
  Fact 2.3: Maine alone constitutes nearly one-half of the total area of New England.
  Fact 2.4: Maine is only the 39th-largest state.
  Fact 2.5: Maine is slightly smaller than Indiana.
  Fact 2.6: The remaining New England states are among the smallest in the U.S.
  Fact 2.7: The smallest state, Rhode Island, is among the remaining New England states.

Retrieved items:
<item 1>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 1>

<item 2>
West Coast of the United States
As of the 2010 Census, the estimated population of the Census Bureau's Pacific Region was approximately 47.8 million (56.9 million if Nevada and Arizona are
included) -- about 15.3% (18.2% with Nevada and Arizona) of US population. The largest city on the west coast of the United States is Los Angeles.
</item 2>

<item 3>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 3>

<item 4>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 4>

<item 5>
Cheaper by the Dozen (2003 film)
Tom's a coach at a college in Indiana, where he had 12 kids. Kate wrote a book to send to her friend to publish it. Tom receives an offer from his friend to
coach at his alma mater in Evanston, IL. Tom accepts the offer, and he and Kate make plans to move to Evanston. So the entire Baker family move there. The
setting at the Bakers' new home is tense. The situation at school is bad. When her book is ready for publication, Kate soon goes on a book tour to promote it.
Tom hires Nora & Hank to manage the little kids. When Nora & Hank arrive, the little kids plan to prank Hank, which they do. The prank makes Nora & Hank refuse
to babysit. Tom berates the young kids for their prank. Kate leaves for her book tour & Tom realizes he ca n't handle the kids on his own. He brings the
football players from work to the family's house for practicing in the living room to prepare for the big game as the children perform chores & their playtime.
But the kids cause trouble at school.
</item 5>

<item 6>
The Family Stone
The plot follows the Christmas holiday misadventures of the Stone family in a small New England town when the eldest son, played by Mulroney, brings his uptight
girlfriend (played by Parker) home with the intention of proposing to her with a cherished heirloom ring. Overwhelmed by the hostile reception, she begs her
sister to join her for emotional support, triggering further complications.
</item 6>

<item 7>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 7>

<item 8>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 8>

<item 9>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 9>

<item 10>
White Stone, Virginia
White Stone is a town in Lancaster County, Virginia, United States. The population was 352 at the 2010 census. The name "White Stone" refers to the
accumulations of white stones in the area's waterways. The stones were dumped there in the colonial era by British ships that dumped their stone ballast to make
room for cargo like tobacco to carry back to England.
</item 10>
=== END ITEM id=ff0acfa4743ff00b ===
