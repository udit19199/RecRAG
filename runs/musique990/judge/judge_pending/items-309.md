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

=== ITEM id=842588da2a529273 ===
Gold sentences and facts:
Sentence 0: Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
  Fact 0.0: Bon 'John' Phan was born on October 10, 1974 in Da Nang, Vietnam.
  Fact 0.1: Bon 'John' Phan is a Vietnamese-American professional poker player.
  Fact 0.2: Bon 'John' Phan is based in Stockton, California.
  Fact 0.3: Bon 'John' Phan is a two-time World Series of Poker bracelet winner.
  Fact 0.4: Bon 'John' Phan is a winner of the World Poker Tour Championships.
  Fact 0.5: Bon 'John' Phan is a four-time final tablist of the World Poker Tour Championships.
Sentence 1: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 1.0: South Central Coast is one of the regions of Vietnam.
  Fact 1.1: South Central Coast consists of the independent municipality of Da Nang and seven other provinces.
  Fact 1.2: The southern provinces Ninh Thuan and Binh Thuan are sometimes seen as part of the Southeast region.
  Fact 1.3: The Paracel Islands (Hoang Sa District) are part of the South Central Coast region.
  Fact 1.4: The Spratly Islands (Truong Sa District) are part of the South Central Coast region.
Sentence 2: The Cái River () is a river of Vietnam. It flows through Khánh Hòa Province and Đắk Lắk Province. The river has a basin area of 1904 km².
  Fact 2.0: The Cai River is a river of Vietnam.
  Fact 2.1: The Cai River flows through Khanh Hoa Province.
  Fact 2.2: The Cai River flows through Dak Lak Province.
  Fact 2.3: The Cai River has a basin area of 1904 square kilometres.

Retrieved items:
<item 1>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 1>

<item 2>
Mueang Phan
Mueang Phan () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 19,326 people.
The "tambon" contains 25 villages.
</item 2>

<item 3>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 3>

<item 4>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 4>

<item 5>
Cái River
The Cái River () is a river of Vietnam. It flows through Khánh Hòa Province and Đắk Lắk Province. The river has a basin area of 1904 km².
</item 5>

<item 6>
John Phan
Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time
World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
</item 6>

<item 7>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 7>

<item 8>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 8>

<item 9>
Graph query row:
entity: Da Nang
relationship: LOCATED_IN
detail: None
related: Vietnam
</item 9>

<item 10>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 10>
=== END ITEM id=842588da2a529273 ===

=== ITEM id=10c88f3654a528ee ===
Gold sentences and facts:
Sentence 0: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 0.0: Sony Music Entertainment Inc. (sometimes known as Sony Music or SME) is an American music corporation.
  Fact 0.1: Sony Music Entertainment is managed and operated by Sony Corporation of America (SCA).
  Fact 0.2: Sony Corporation of America is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 0.3: Sony Music Entertainment was first founded in 1929 as American Record Corporation (ARC).
  Fact 0.4: In 1938, ARC was renamed Columbia Recording Corporation, following ARC's acquisition by CBS.
  Fact 0.5: In 1966, the company was reorganized to become CBS Records.
  Fact 0.6: In 1987, Sony Corporation of Japan bought the company.
  Fact 0.7: In 1991, Sony renamed the company SME.
  Fact 0.8: Sony Music is the world's second largest recorded music company, after Universal Music Group.
Sentence 1: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 1.0: The Right Stuff Records is a reissue record label.
  Fact 1.1: The Right Stuff Records was part of EMI.
  Fact 1.2: EMI is now owned by Universal Music Group.
  Fact 1.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 2: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 2.0: Santa Monica was long inhabited by the Tongva people.
  Fact 2.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 2.2: The first non-indigenous group to set foot in the Santa Monica area was the party of explorer Gaspar de Portolà.
  Fact 2.3: Portolà's party camped near the present-day intersection of Barrington and Ohio Avenues on August 3, 1769.
  Fact 2.4: One version says Santa Monica was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 2.5: The feast day of Saint Monica is actually May 4.
  Fact 2.6: Another version says Juan Crespí named the city on account of a pair of springs.
  Fact 2.7: The springs, the Kuruvungna Springs (Serra Springs), were reminiscent of the tears Saint Monica shed over her son's early impiety.
Sentence 3: Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
  Fact 3.0: Långa nätter is the debut album by singer-songwriter Melissa Horn.
  Fact 3.1: Långa nätter was released April 30, 2008, on Sony Music Entertainment.
  Fact 3.2: Långa nätter was produced by Lasse Englund and Jan Radesjö.
  Fact 3.3: The album Långa nätter features the singles 'Långa nätter', 'En famn för mig' and 'Som jag hade dig förut'.
  Fact 3.4: 'Som jag hade dig förut' is a duet with Lars Winnerbäck.

Retrieved items:
<item 1>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 1>

<item 2>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 2>

<item 3>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 3>

<item 4>
Infruset
On October 28, 2012, the first public performance of "Infruset" was celebrated as cinema event with broadcasts in cinemas and theaters in Sweden, Germany and
Switzerland. The premiere consisted of two parts – a biography of Gustaf Fröding and interviews with band members, and the live performance of the new songs.
</item 4>

<item 5>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 5>

<item 6>
Kadayawan Festival
The Kadayawan Festival is an annual festival in the city of Davao in the Philippines. Its name derives from the friendly greeting "Madayaw", from the Dabawenyo
word "dayaw", meaning good, valuable, superior or beautiful. The festival is a celebration of life, a thanksgiving for the gifts of nature, the wealth of
culture, the bounties of harvest and serenity of living. It is held every third week of August.
</item 6>

<item 7>
Melodifestivalen 2003
Melodifestivalen 2003 was the selection for the 43rd song to represent Sweden at the Eurovision Song Contest. It was the 42nd time that this system of picking a
song had been used. Five semi-finals had taken place to select the ten songs for the final, in Jönköping, Gothenburg, Luleå, Sundsvall and a Second Chance round
in Stockholm. The final was broadcast on SVT1 and Sveriges Radio's P4 network. The show was watched by 1,230,751 people.
</item 7>

<item 8>
The Feast in the House of Levi
The Feast in the House of Levi or Christ in the House of Levi is a 1573 painting by Italian painter Paolo Veronese and one of the largest canvases of the 16th
century, measuring . It is now in the Gallerie dell'Accademia in Venice. It was painted by Veronese for the rear wall of the refectory of the Basilica di Santi
Giovanni e Paolo, a Dominican friary, as a "Last Supper", to replace an earlier work by Titian destroyed in the fire of 1571.
</item 8>

<item 9>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 9>

<item 10>
Långa nätter
Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and
Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
</item 10>
=== END ITEM id=10c88f3654a528ee ===

=== ITEM id=b3706da558a0eacf ===
Gold sentences and facts:
Sentence 0: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of scientific works of the Hellenistic Era.
  Fact 0.0: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun.
  Fact 0.1: Heliocentrism places the Sun at the center of the Solar System.
  Fact 0.2: Historically, heliocentrism was opposed to geocentrism.
  Fact 0.3: Geocentrism placed the Earth at the center.
  Fact 0.4: The notion that the Earth revolves around the Sun was proposed as early as the 3rd century BC by Aristarchus of Samos.
  Fact 0.5: At least in the medieval world, Aristarchus's heliocentrism attracted little attention.
  Fact 0.6: The little attention may have been because of the loss of scientific works of the Hellenistic Era.
Sentence 1: Solgränd (Swedish: "Sun Alley") is an alley in Gamla stan, the old town of Stockholm, Sweden. It connects the Stortorget square to the street Prästgatan. It is a parallel street to Storkyrkobrinken, Ankargränd, Spektens gränd, and Kåkbrinken.
  Fact 1.0: Solgränd (Swedish: "Sun Alley") is an alley in Gamla stan, the old town of Stockholm, Sweden.
  Fact 1.1: Solgränd connects the Stortorget square to the street Prästgatan.
  Fact 1.2: Solgränd is a parallel street to Storkyrkobrinken, Ankargränd, Spektens gränd, and Kåkbrinken.

Retrieved items:
<item 1>
Solis Glacier
Solis Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica extending 2.8 km in southeast-northwest direction and 1.8 km in
southwest-northeast direction and draining the north slopes of Breznik Heights to flow northwestwards into Yankee Harbour.
</item 1>

<item 2>
Moons of Jupiter
There are 69 known moons of Jupiter. This gives Jupiter the largest number of moons with reasonably stable orbits of any planet in the Solar System. The most
massive of the moons are the four Galilean moons, which were independently discovered in 1610 by Galileo Galilei and Simon Marius and were the first objects
found to orbit a body that was neither Earth nor the Sun. From the end of the 19th century, dozens of much smaller Jovian moons have been discovered and have
received the names of lovers or daughters of the Roman god Jupiter or his Greek equivalent Zeus. The Galilean moons are by far the largest and most massive
objects to orbit Jupiter, with the remaining 65 known moons and the rings together comprising just 0.003% of the total orbiting mass.
</item 2>

<item 3>
Antarctica
Meteorites from Antarctica are an important area of study of material formed early in the solar system; most are thought to come from asteroids, but some may
have originated on larger planets. The first meteorite was found in 1912, and named the Adelie Land meteorite. In 1969, a Japanese expedition discovered nine
meteorites. Most of these meteorites have fallen onto the ice sheet in the last million years. Motion of the ice sheet tends to concentrate the meteorites at
blocking locations such as mountain ranges, with wind erosion bringing them to the surface after centuries beneath accumulated snowfall. Compared with
meteorites collected in more temperate regions on Earth, the Antarctic meteorites are well-preserved.
</item 3>

<item 4>
Sun
The Sun is the star at the center of the Solar System. It is a nearly perfect sphere of hot plasma, with internal convective motion that generates a magnetic
field via a dynamo process. It is by far the most important source of energy for life on Earth. Its diameter is about 1.39 million kilometers, i.e. 109 times
that of Earth, and its mass is about 330,000 times that of Earth, accounting for about 99.86% of the total mass of the Solar System. About three quarters of the
Sun's mass consists of hydrogen (~ 73%); the rest is mostly helium (~ 25%), with much smaller quantities of heavier elements, including oxygen, carbon, neon,
and iron.
</item 4>

<item 5>
Charles T. Kowal
Charles Thomas Kowal (November 8, 1940 – November 28, 2011) was an American astronomer known for his observations and discoveries in the Solar System. As a
staff astronomer at Caltech's Mount Wilson and Palomar Mountain observatories between 1961 and 1984, he found the first of a new class of Solar System objects,
the centaurs, discovered two moons of the planet Jupiter, and discovered or co-discovered a number of asteroids, comets and supernovae. He was awarded the James
Craig Watson Medal for his contributions to astronomy in 1979.
</item 5>

<item 6>
788 Hohensteina
788 Hohensteina is a main-belt asteroid discovered on April 4, 1914, by Franz Kaiser at Heidelberg-Königstuhl State Observatory. Named for castle Hohenstein
located in the Taunus mountains.
</item 6>

<item 7>
Equinox
The equinoxes, along with solstices, are directly related to the seasons of the year. In the northern hemisphere, the vernal equinox (March) conventionally
marks the beginning of spring in most cultures and is considered the start of the New Year in Hindu calendar and the Persian calendar or Iranian calendars as
Nowruz (means new day), while the autumnal equinox (September) marks the beginning of autumn.
</item 7>

<item 8>
Hellenistic period
Astronomers like Hipparchus (c. 190 – c. 120 BC) built upon the measurements of the Babylonian astronomers before him, to measure the precession of the Earth.
Pliny reports that Hipparchus produced the first systematic star catalog after he observed a new star (it is uncertain whether this was a nova or a comet) and
wished to preserve astronomical record of the stars, so that other new stars could be discovered. It has recently been claimed that a celestial globe based on
Hipparchus's star catalog sits atop the broad shoulders of a large 2nd-century Roman statue known as the Farnese Atlas. Another astronomer, Aristarchos of Samos
developed a heliocentric system.
</item 8>

<item 9>
Dalton Minimum
The Dalton Minimum was a period of low sunspot count, representing low solar activity, named after the English meteorologist John Dalton, lasting from about
1790 to 1830 or 1796 to 1820, corresponding to the period solar cycle 4 to solar cycle 7.
</item 9>

<item 10>
WASP-12
In 2008, the extrasolar planet WASP-12b was discovered orbiting WASP-12 by the transit method. Its high carbon-to-oxygen ratio indicates that rocky planets that
might have formed in the star system; it may be a carbon planet.
</item 10>

<item 11>
Pavonis Mons
Pavonis Mons (Latin for "peacock mountain") is a large shield volcano located in the Tharsis region of the planet Mars. It is the middle member of a chain of
three volcanic mountains (collectively known as the Tharsis Montes) that straddle the Martian equator between longitudes 235°E and 259°E. The volcano was
discovered by the Mariner 9 spacecraft in 1971, and was originally called Middle Spot. Its name formally became Pavonis Mons in 1973. The equatorial location of
its peak and its height make it the ideal terminus for a space elevator, and it has often been proposed as a space elevator location, especially in science
fiction.
</item 11>

<item 12>
Wonders of the Solar System
Wonders of the Solar System is a 2010 television series co-produced by the BBC and Science Channel, and hosted by physicist Brian Cox. "Wonders of the Solar
System" was first broadcast in the United Kingdom on BBC Two on 7 March 2010. The series comprises five episodes, each of which focuses on an aspect of the
Solar System and features a 'wonder' relevant to the theme. The series was described as one of the most successful to appear on BBC Two in recent years. An
accompanying book with the same name was also published.
</item 12>

<item 13>
Olympus Mons
Olympus Mons (/ əˌlɪmpəs ˈmɒnz, oʊ -, - ˈmɒns /; Latin for Mount Olympus) is a very large shield volcano on the planet Mars. By one measure, it has a height of
nearly 22 km (13.6 mi or 72,000 ft). Olympus Mons stands about two and a half times as tall as Mount Everest's height above sea level. It is the tallest
mountain of all planets and other rounded bodies in the Solar System, and is the second tallest mountain in the Solar System overall, after Rheasilvia on the
Asteroid Vesta. It is the youngest of the large volcanoes on Mars, having formed during Mars's Hesperian Period. It is currently the largest volcano discovered
in the Solar System and had been known to astronomers since the late 19th century as the albedo feature Nix Olympica (Latin for ``Olympic Snow ''). Its
mountainous nature was suspected well before space probes confirmed its identity as a mountain.
</item 13>

<item 14>
PSR J1719−1438
PSR J1719-1438 was discovered in 2011 by the High Time Resolution Survey, a radio astronomy search for astronomical objects that rapidly vary in radio
brightness, such as pulsars. Timing measurements using the Parkes Telescope and Lovell Telescope showed that it has a low-mass companion: PSR J1719-1438 b. The
companion has a mass similar to that of Jupiter, but 40% of the diameter. It orbits the pulsar with a period of 2 hours 10 minutes and 37 seconds, at a distance
of around 600,000 km (0.89 solar radii). The companion is likely the remnant of a star whose outer layers were siphoned off by the more massive pulsar.
Calculations show the companion has a minimum density of 23 grams per cubic centimeter and is probably an ultra-low-mass carbon–oxygen white dwarf.
</item 14>

<item 15>
History of science
Indian astronomer and mathematician Aryabhata (476-550), in his Aryabhatiya (499) introduced a number of trigonometric functions (including sine, versine,
cosine and inverse sine), trigonometric tables, and techniques and algorithms of algebra. In 628 AD, Brahmagupta suggested that gravity was a force of
attraction. He also lucidly explained the use of zero as both a placeholder and a decimal digit, along with the Hindu-Arabic numeral system now used universally
throughout the world. Arabic translations of the two astronomers' texts were soon available in the Islamic world, introducing what would become Arabic numerals
to the Islamic World by the 9th century. During the 14th–16th centuries, the Kerala school of astronomy and mathematics made significant advances in astronomy
and especially mathematics, including fields such as trigonometry and analysis. In particular, Madhava of Sangamagrama is considered the "founder of
mathematical analysis".
</item 15>

<item 16>
541 Deborah
Deborah (minor planet designation: 541 Deborah) is a minor planet orbiting the Sun. It was discovered by Max Wolf on August 4, 1904. The semi-major axis of the
orbit lies just inside the 5/2 Kirkwood gap, located at 2.824 AU. It was named after the biblical character Deborah.
</item 16>

<item 17>
Noon
Solar noon is when the Sun transits the local celestial meridian; this is when the sun is at its highest altitude in the sky, at 12 noon apparent solar time.
The local or clock time of solar noon depends on the longitude and date.
</item 17>

<item 18>
Saturn
Saturn has an intrinsic magnetic field that has a simple, symmetric shape – a magnetic dipole. Its strength at the equator – 0.2 gauss (20 µT) – is
approximately one twentieth of that of the field around Jupiter and slightly weaker than Earth's magnetic field. As a result, Saturn's magnetosphere is much
smaller than Jupiter's. When Voyager 2 entered the magnetosphere, the solar wind pressure was high and the magnetosphere extended only 19 Saturn radii, or 1.1
million km (712,000 mi), although it enlarged within several hours, and remained so for about three days. Most probably, the magnetic field is generated
similarly to that of Jupiter – by currents in the liquid metallic-hydrogen layer called a metallic-hydrogen dynamo. This magnetosphere is efficient at
deflecting the solar wind particles from the Sun. The moon Titan orbits within the outer part of Saturn's magnetosphere and contributes plasma from the ionized
particles in Titan's outer atmosphere. Saturn's magnetosphere, like Earth's, produces aurorae.
</item 18>

<item 19>
Arsia Mons
Arsia Mons is the southernmost of three volcanos (collectively known as Tharsis Montes) on the Tharsis bulge near the equator of the planet Mars. To its north
is Pavonis Mons, and north of that is Ascraeus Mons. The tallest volcano in the Solar System, Olympus Mons, is to its northwest. Its name comes from a
corresponding albedo feature on a map by Giovanni Schiaparelli, which he named in turn after the legendary Roman forest of Arsia Silva.
</item 19>

<item 20>
Project Daedalus
Project Daedalus was a study conducted between 1973 and 1978 by the British Interplanetary Society to design a plausible unmanned interstellar spacecraft.
Intended mainly as a scientific probe, the design criteria specified that the spacecraft had to use existing or near-future technology and had to be able to
reach its destination within a human lifetime. Alan Bond led a team of scientists and engineers who proposed using a fusion rocket to reach Barnard's Star 5.9
light years away. The trip was estimated to take 50 years, but the design was required to be flexible enough that it could be sent to any other target star.
</item 20>

<item 21>
Nebular hypothesis
The nebular hypothesis is the most widely accepted model in the field of cosmogony to explain the formation and evolution of the Solar System (as well as other
planetary systems). It suggests that the Solar System formed from nebulous material. The theory was developed by Immanuel Kant and published in his Allgemeine
Naturgeschichte und Theorie des Himmels (``Universal Natural History and Theory of the Heavens ''), published in 1755. Originally applied to the Solar System,
the process of planetary system formation is now thought to be at work throughout the Universe. The widely accepted modern variant of the nebular hypothesis is
the solar nebular disk model (SNDM) or solar nebular model. It offered explanations for a variety of properties of the Solar System, including the nearly
circular and coplanar orbits of the planets, and their motion in the same direction as the Sun's rotation. Some elements of the original nebular hypothesis are
echoed in modern theories of planetary formation, but most elements have been superseded.
</item 21>

<item 22>
Erna Solberg
Erna Solberg (; born 24 February 1961) is a Norwegian politician serving as Prime Minister of Norway since 2013 and Leader of the Conservative Party since May
2004.
</item 22>

<item 23>
Avicenna
Avicenna's astronomical writings had some influence on later writers, although in general his work could be considered less developed than Alhazen or Al-Biruni.
One important feature of his writing is that he considers mathematical astronomy as a separate discipline to astrology. He criticized Aristotle's view of the
stars receiving their light from the Sun, stating that the stars are self-luminous, and believed that the planets are also self-luminous. He claimed to have
observed Venus as a spot on the Sun. This is possible, as there was a transit on May 24, 1032, but Avicenna did not give the date of his observation, and modern
scholars have questioned whether he could have observed the transit from his location at that time; he may have mistaken a sunspot for Venus. He used his
transit observation to help establish that Venus was, at least sometimes, below the Sun in Ptolemaic cosmology, i.e. the sphere of Venus comes before the sphere
of the Sun when moving out from the Earth in the prevailing geocentric model.
</item 23>

<item 24>
Nebular hypothesis
The birth of the modern widely accepted theory of planetary formation -- the solar nebular disk model (SNDM) -- can be traced to the Soviet astronomer Victor
Safronov. His 1969 book Evolution of the protoplanetary cloud and formation of the Earth and the planets, which was translated to English in 1972, had a long -
lasting effect on the way scientists think about the formation of the planets. In this book almost all major problems of the planetary formation process were
formulated and some of them solved. Safronov's ideas were further developed in the works of George Wetherill, who discovered runaway accretion. While originally
applied only to the Solar System, the SNDM was subsequently thought by theorists to be at work throughout the Universe; as of 1 December 2017 astronomers have
discovered 3,710 extrasolar planets in our galaxy.
</item 24>

<item 25>
81 Ceti
81 Ceti (abbreviated 81 Cet) is the Flamsteed designation of a G-type giant star approximately 331 light years away in the constellation of Cetus. Based on its
mass of 2.4 solar masses, it was an A-type star when it was a main-sequence star.
</item 25>

<item 26>
Matej Sternen
Sternen was born in Verd, now part of the Carniolan municipality of Vrhnika, then part of the Austro-Hungarian Empire. He attended the secondary school in Krško
and attended technical school in Graz between 1888 and 1891. After finishing the school in Graz, he enrolled at the Academy of Fine Arts in Vienna. In 1897 he
left Vienna for Munich, where he studied at Anton Ažbe's private art school. He lived and worked in the Bavarian capital until Ažbe's death in 1905.
</item 26>

<item 27>
Galactic year
The galactic year, also known as a cosmic year, is the duration of time required for the Sun to orbit once around the center of the Milky Way Galaxy. Estimates
of the length of one orbit range from 225 to 250 million terrestrial years. The Solar System is traveling at an average speed of 828,000 km / h (230 km / s) or
514,000 mph (143 mi / s) within its trajectory around the galactic center, a speed at which an object could circumnavigate the Earth's equator in 2 minutes and
54 seconds; that speed corresponds to approximately one 1300th of the speed of light.
</item 27>

<item 28>
Montes Carpatus
Montes Carpatus is a mountain range that forms the southern edge of the Mare Imbrium on the Moon. The selenographic coordinates of this range are 14.5° N, 24.4°
W, and the formation has an overall diameter of . They were named by astronomer Johann Heinrich von Mädler after the Carpathian Mountains in Central Europe.
</item 28>

<item 29>
RX J1856.5−3754
RX J1856.5−3754 (also called RX J185635−3754, RX J185635−375, and various other designations) is a nearby neutron star in the constellation Corona Australis.
</item 29>

<item 30>
Solgränd
Solgränd (Swedish: "Sun Alley") is an alley in Gamla stan, the old town of Stockholm, Sweden. It connects the Stortorget square to the street Prästgatan. It is
a parallel street to Storkyrkobrinken, Ankargränd, Spektens gränd, and Kåkbrinken.
</item 30>

<item 31>
NGC 210
NGC 210 is a barred spiral galaxy located roughly 67 million light-years from the Solar System in the constellation Cetus. It was discovered on October 3, 1785
by William Herschel and later added to the New General Catalogue.
</item 31>

<item 32>
557 Violetta
Violetta (minor planet designation: 557 Violetta) is a minor planet orbiting the Sun that was discovered by German astronomer Max Wolf on 26 January 1905 in
Heidelberg. In light of M. F. Wolf's penchant ca. 1905 for naming asteroids after operatic heroines, it is likely that 557 Violetta is named after the
protagonist of Giuseppe Verdi's famous opera "La Traviata".
</item 32>

<item 33>
The North Star (anti-slavery newspaper)
The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass.
The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in
Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all,
and we are all Brethren. ''
</item 33>

<item 34>
Mercury (planet)
Mercury is the smallest and innermost planet in the Solar System. Its orbital period around the Sun of 88 days is the shortest of all the planets in the Solar
System. It is named after the Roman deity Mercury, the messenger to the gods.
</item 34>

<item 35>
Guardians of the Galaxy (film)
Perlman began working on the screenplay in 2009. Producer Kevin Feige first publicly mentioned Guardians of the Galaxy as a potential film in 2010 and Marvel
Studios announced it was in active development at the San Diego Comic - Con International in July 2012. Gunn was hired to write and direct the film that
September. In February 2013, Pratt was hired to play Peter Quill / Star - Lord, and the supporting cast members were subsequently confirmed. Principal
photography began in July 2013 at Shepperton Studios in England, with filming continuing in London before wrapping up in October 2013. Post-production was
finished on July 7, 2014.
</item 35>

<item 36>
Dorsa Barlow
Dorsa Barlow is a wrinkle ridge system on the Moon, in Mare Tranquilitatis near the border with Mare Serenitatis, centered at . It is about 110 km long and was
named after British crystallographer William Barlow in 1976.
</item 36>

<item 37>
Kappa Fornacis
In terms of an object on the celestial sphere, Kappa Fornacis is a fifth magnitude star that lies close to the border between the northerly border of Fornax
with Cetus. At magnitude 5.2, it is approximately the seventh-brightest star in the constellation.
</item 37>

<item 38>
Gordon J. Garradd
Garradd was born in Australia and lived his early life in Sydney, Canberra, Oberon, and Tamworth. Astronomy has been an interest since his childhood, and he has
built many telescopes himself, starting with a 20 cm (8") f/7 Newtonian while still in high school, graduating to making mirrors up to 46 cm (18″) diameter and
mounts up to the fork mount for the 46 cm f/5.4 Newtonian, and German equatorial mounted 25 cm (10") f/4.1 that he used for observing near-Earth asteroids and
comets.
</item 38>

<item 39>
Giovanni Gioseffo dal Sole
Giovanni Gioseffo dal Sole (10 December 1654 – 22 July 1719) was an Italian painter and engraver from Bologna, active in the late-Baroque period. Upon the death
of Carlo Cignani, Gioseffo dal Sole became among the most prominent painters in Bologna, described as the "Guido Moderno".
</item 39>

<item 40>
2997 Cabrera
It was discovered by the Felix Aguilar Observatory at Leoncito Astronomical Complex, Argentina, on 17 June 1974. It orbits the Sun in the central main-belt at a
distance of 2.0–3.1 AU once every 4 years and 1 month (1,492 days). Its orbit has an eccentricity of 0.20 and an inclination of 7° with respect to the ecliptic.
</item 40>

<item 41>
Olbers' paradox
In astrophysics and physical cosmology, Olbers' paradox, named after the German astronomer Heinrich Wilhelm Olbers (1758–1840), also known as the "dark night
sky paradox", is the argument that the darkness of the night sky conflicts with the assumption of an infinite and eternal static universe. The darkness of the
night sky is one of the pieces of evidence for a dynamic universe, such as the Big Bang model. In the hypothetical case that the universe is static, homogeneous
at a large scale, and populated by an infinite number of stars, then any line of sight from Earth must end at the (very bright) surface of a star and hence the
night sky should be completely illuminated and very bright. This contradicts the observed darkness and non-uniformity of the night.
</item 41>

<item 42>
GD 40
GD 40 is a white dwarf in the constellation Cetus. The star's spectrum has been found to show traces of external of metal contamination due to disruption of an
extrasolar dwarf planet or an asteroid. The disrupted object should have had roughly the same mass of the Solar System asteroid 3 Juno.
</item 42>

<item 43>
Heliocentrism
Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was
opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC
by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of
scientific works of the Hellenistic Era.
</item 43>

<item 44>
Callisto (moon)
Formerly proposed for a launch in 2020, the Europa Jupiter System Mission (EJSM) was a joint NASA/ESA proposal for exploration of Jupiter's moons. In February
2009 it was announced that ESA/NASA had given this mission priority ahead of the Titan Saturn System Mission. ESA's contribution still faced funding competition
from other ESA projects. EJSM consisted of the NASA-led Jupiter Europa Orbiter, the ESA-led Jupiter Ganymede Orbiter, and possibly a JAXA-led Jupiter
Magnetospheric Orbiter.
</item 44>

<item 45>
History of the Goddard Space Flight Center
Goddard Space Flight Center is NASA's first, and oldest, space center. It is named after Dr. Robert H. Goddard, the father of modern rocketry. Throughout its
history, the center has managed, developed, and operated many notable missions, including the Cosmic Background Explorer, the Hubble Space Telescope, the
Tracking and Data Relay Satellite System (TDRSS), the Lunar Reconnaissance Orbiter, and the Solar Dynamics Observatory.
</item 45>

<item 46>
Oxygen
Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites, but were long unable to
obtain reference values for the isotope ratios in the Sun, believed to be the same as those of the primordial solar nebula. Analysis of a silicon wafer exposed
to the solar wind in space and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than does the Earth. The
measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of dust grains that
formed the Earth.
</item 46>

<item 47>
Neptune
An alternative concept is that they formed closer to the Sun, where the matter density was higher, and then subsequently migrated to their current orbits after
the removal of the gaseous protoplanetary disc. This hypothesis of migration after formation is favoured, due to its ability to better explain the occupancy of
the populations of small objects observed in the trans-Neptunian region. The current most widely accepted explanation of the details of this hypothesis is known
as the Nice model, which explores the effect of a migrating Neptune and the other giant planets on the structure of the Kuiper belt.
</item 47>

<item 48>
NGC 47
NGC 47 (also known as NGC 58, MCG -1-1-55, IRAS00119-0726 and PGC 967) is a barred spiral galaxy in the constellation Cetus, discovered in 1886 by Ernst Wilhelm
Leberecht Tempel. Its alternate name NGC 58 is due to the observation by Lewis Swift, who was unaware that Tempel had already discovered the celestial object
earlier. It appears as a small, faint spiral nebula with a bright core and is slightly oval.
</item 48>

<item 49>
Jupiter
Jupiter has been called the Solar System's vacuum cleaner, because of its immense gravity well and location near the inner Solar System. It receives the most
frequent comet impacts of the Solar System's planets. It was thought that the planet served to partially shield the inner system from cometary bombardment.
However, recent computer simulations suggest that Jupiter does not cause a net decrease in the number of comets that pass through the inner Solar System, as its
gravity perturbs their orbits inward roughly as often as it accretes or ejects them. This topic remains controversial among scientists, as some think it draws
comets towards Earth from the Kuiper belt while others think that Jupiter protects Earth from the alleged Oort cloud. Jupiter experiences about 200 times more
asteroid and comet impacts than Earth.A 1997 survey of early astronomical records and drawings suggested that a certain dark surface feature discovered by
astronomer Giovanni Cassini in 1690 may have been an impact scar. The survey initially produced eight more candidate sites as potential impact observations that
he and others had recorded between 1664 and 1839. It was later determined, however, that these candidate sites had little or no possibility of being the results
of the proposed impacts.More recent discoveries include the following:
</item 49>

<item 50>
Galactic year
The galactic year, also known as a cosmic year, is the duration of time required for the Sun to orbit once around the center of the Milky Way Galaxy. Estimates
of the length of one orbit range from 225 to 250 million terrestrial years. The Solar System is traveling at an average speed of 828,000 km / h (230 km / s) or
514,000 mph (143 mi / s) within its trajectory around the galactic center, a speed at which an object could circumnavigate the Earth's equator in 2 minutes and
54 seconds; that speed corresponds to approximately 1 / 1300 of the speed of light.
</item 50>
=== END ITEM id=b3706da558a0eacf ===

=== ITEM id=1b2a719fb08268de ===
Gold sentences and facts:
Sentence 0: The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the largest completely within the state.
  Fact 0.0: The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland.
  Fact 0.1: There are three main river drainages for central Maryland.
  Fact 0.2: The Potomac River lies to the west of central Maryland and passes through Washington, D.C.
  Fact 0.3: The Patapsco River lies to the northeast of central Maryland and passes through Baltimore.
  Fact 0.4: The Patuxent River lies between the Potomac River and the Patapsco River.
  Fact 0.5: The Patuxent watershed had a rapidly growing population of 590,769 in 2000.
  Fact 0.6: The Patuxent River is the largest river entirely within Maryland.
  Fact 0.7: The Patuxent River is the longest river entirely within Maryland.
  Fact 0.8: The Patuxent watershed is the largest watershed completely within Maryland.
Sentence 1: A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years (average 9.85). A US breed club survey puts the average lifespan at 9.4 years. 1 in 4 lived to 13 years or more while 1 in 5 do n't live past 5 years.
  Fact 1.0: A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years.
  Fact 1.1: A UK Kennel Club survey puts the average lifespan of the breed at 9.85 years.
  Fact 1.2: A US breed club survey puts the average lifespan of the breed at 9.4 years.
  Fact 1.3: 1 in 4 of the breed lived to 13 years or more.
  Fact 1.4: 1 in 5 of the breed do not live past 5 years.

Retrieved items:
<item 1>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 1>

<item 2>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 2>

<item 3>
Golden Retriever
The Golden Retriever was originally bred in Scotland in the mid-19th century. At that time, wildfowl hunting was a popular sport for the wealthy Scottish elite,
but the existing retriever breeds were inadequate for retrieving downed game from both water and land. Retrieving from both land and water was necessary because
the hunting grounds of the time were pocketed with marshy ponds and rivers. Consequently, the best water spaniels were crossed with the existing retrievers,
resulting in the establishment of the breed today known as the Golden Retriever. The Golden Retriever was first developed near Glen Affric in Scotland, at
``Guisachan '', the highland estate of Dudley Marjoribanks, 1st Baron Tweedmouth. For many years, what breeds were originally crossed was disputed, but in 1952,
the publication of Marjoribanks' breeding records from 1835 to 1890 dispelled the myth concerning the purchase of a whole troupe of Russian tracker sheepdogs
from a visiting circus; instead it details a careful line - breeding program. Commonly, the breed is said to have originated from the Russian tracker.
</item 3>

<item 4>
Beaurivage River
The Beaurivage River is a river in Quebec that flows from Thetford Mines and empties in the Chaudière River, near Saint-Romuald, Quebec. It is a body of water
mostly known for its annual canoe race beginning at Saint-Patrice-de-Beaurivage, Quebec and finishing at Saint-Gilles, Quebec.
</item 4>

<item 5>
Little Crooked Run
Little Crooked Run is a tributary of Tomhicken Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North
Union Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. The
main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pottsville Formation and the main soil is the Hazleton soil.
</item 5>

<item 6>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 6>

<item 7>
Pelican Rapids, Manitoba
Pelican Rapids is a community in the Canadian province of Manitoba. The Shoal River 65A Indian Reserve is adjacent to the community and is home to some members
of the Sapotaweyak Cree Nation.
</item 7>

<item 8>
Royal Parker
Royal Pollokoff (April 8, 1929 – January 8, 2016), better known by the stage name Royal Parker, was an American television personality. In a broadcasting career
spanning the 1940s–1990s, he appeared in various roles, becoming a staple on television screens in the Baltimore, Maryland, area.
</item 8>

<item 9>
Parramatta River
The Parramatta River is an intermediate tide dominated, drowned valley estuary located in Sydney, New South Wales, Australia. With an average depth of , the
Parramatta River is the main tributary of Sydney Harbour, a branch of Port Jackson. Secondary tributaries include the smaller Lane Cove and Duck rivers.
</item 9>

<item 10>
Portugal
There are more than 100 freshwater fish species, varying from the giant European catfish (in the Tagus International Natural Park) to some small and endemic
species that live only in small lakes (along the western portion of country, for example). Some of these rare and specific species are highly endangered because
of habitat loss, pollution and drought. Up-welling along the west coast of Portugal makes the sea extremely rich in nutrients and diverse species of marine
fish; the Portuguese marine waters are one of the richest in the world. Marine fish species are more common, and include thousands of species, such as the
sardine (Sardina pilchardus), tuna and Atlantic mackerel. Bioluminescent species are also well represented (including species in different colour spectrum and
forms), like the glowing plankton that are possible to observe in some beaches.
</item 10>

<item 11>
Orange River
Orange Gariep, Oranje, Senqu River Sunset over the Orange River near Upington in the Northern Cape Countries Lesotho, South Africa, Namibia Tributaries - right
Caledon River, Vaal River, Fish River (Namibia) Landmarks Gariep Dam, Augrabies Falls Source Thaba Putsoa - location Maloti Mountains (Drakensberg), Lesotho -
elevation 3,350 m (10,991 ft) Mouth Alexander Bay - location Atlantic Ocean Length 2,200 km (1,367 mi) Basin 973,000 km (375,677 sq mi) Discharge - average 365
m / s (12,890 cu ft / s) The course and watershed of the Orange River, Caledon River and Vaal River. This map shows a conservative border for the watershed.
Specifically, the Kalahari basin is excluded, as some sources say it is endorheic. Some other sources using computational methods show a basin which includes
parts of Botswana (and hence of the Kalahari).
</item 11>

<item 12>
Crooked Run (Catawissa Creek tributary)
Crooked Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North Union
Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. However,
it is impaired by atmospheric deposition. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pocono Formation and the main
soils are the Leck Kill soil and the Hazleton soil.
</item 12>

<item 13>
Elliott Bay
Elliott Bay is a part of the Central Basin region of Puget Sound in the U.S. state of Washington that extends southeastward between West Point in the north and
Alki Point in the south. Seattle was founded on this body of water in the 1850s and has since grown to encompass it completely. The waterway it provides to the
Pacific Ocean has served as a key element of the city's economy, enabling the Port of Seattle to become one of the busiest ports in the United States.
</item 13>

<item 14>
Swift River (Teslin Lake)
The Swift River is a river that begins in Yukon Territory and flows southwest into British Columbia to its mouth at the east side of Teslin Lake on the Teslin
River system. The river drains the uppermost portion of the Cassiar Mountains and in its lower reaches traverses the Nisutlin Plateau, which lies along the east
side of Teslin Lake north of the mouth of the Jennings River, which is to the south of the Swift.
</item 14>

<item 15>
John W. Nyquist
John Walfrid Nyquist (born February 11, 1933) is a retired a vice admiral in the United States Navy. He was born in San Diego, California, the son of rear
admiral Nels Walfrid Nyquist and Irma Beske. He attended the University of Minnesota and United States Naval Academy, graduating from the latter in 1955. He is
a former commander of Destroyer Squadron 26, Destroyer Squadron 20, USS "Semmes" (DDG-18) and Cruiser-Destroyer Group Five. He also worked in the Office of the
Chief of Naval Operations as Assistant Deputy Chief of Naval Operations, Surface Warfare, and Assistant Chief of Naval Operations, Surface Warfare. He retired
in 1991. His awards include the Distinguished Service Medal, the Legion of Merit, the Bronze Star, the Meritorious Service Medal, the Navy Commendation Medal
two Meritorious Unit Commendations. In retirement he worked for Trex Enterprises Corporation, and is currently a defense consultant. He resides in Coronado,
California, with his wife Penelope Ann Lyon.
</item 15>

<item 16>
Chesapeake Bay Retriever
A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years (average 9.85). A US breed club survey puts the average lifespan at 9.4 years. 1 in
4 lived to 13 years or more while 1 in 5 do n't live past 5 years.
</item 16>

<item 17>
Iberian frog
The Iberian frog,Iberian stream frog or rana patilarga ("Rana iberica") is a species of frog in the family Ranidae found in Portugal and Spain. Its natural
habitats are rivers, mountain streams and swamps. It is threatened by habitat loss, introduced species, climate change, water contamination, and increased
ultraviolet radiation.
</item 17>

<item 18>
Coles Creek (Pennsylvania)
Coles Creek (also known as Cole's Creek) is a tributary of Fishing Creek, in Columbia County, Pennsylvania and Sullivan County, Pennsylvania, in the United
States. It is long and is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form
Fishing Creek. The creek is on the edge of Columbia County and parts of its watershed are in Luzerne County.
</item 18>

<item 19>
Philadelphia
Historically, Philadelphia sourced its water by the Fairmount Water Works, the nation's first major urban water supply system. In 1909, Water Works was
decommissioned as the city transitioned to modern sand filtration methods. Today, the Philadelphia Water Department (PWD) provides drinking water, wastewater
collection, and stormwater services for Philadelphia, as well as surrounding counties. PWD draws about 57 percent of its drinking water from the Delaware River
and the balance from the Schuylkill River. The public wastewater system consists of three water pollution control plants, 21 pumping stations, and about 3,657
miles of sewers. A 2007 investigation by the Environmental Protection Agency found elevated levels of Iodine-131 in the city's potable water.[citation needed]
In 2012, the EPA's readings discovered that the city had the highest readings of I-131 in the nation. The city campaigned against an Associated Press report
that the high levels of I-131 were the results of local gas drilling in the Upper Delaware River.[citation needed]
</item 19>

<item 20>
Elephant seal
Elephant seals spend up to 80% of their lives in the ocean. They can hold their breath for more than 100 minutes -- longer than any other noncetacean mammal.
Elephant seals dive to 1,550 m beneath the ocean's surface (the deepest recorded dive of an elephant seal is 2,388 m (7,835 ft) by a southern elephant seal).
The average depth of their dives is about 300 to 600 m (980 to 1,970 ft), typically for around 20 minutes for females and 60 minutes for males, as they search
for their favorite foods, which are skates, rays, squid, octopuses, eels, small sharks and large fish. Their stomachs also often contain gastroliths. They spend
only brief amounts of time at the surface to rest in between dives (2 - 3 minutes). Females tend to dive a bit deeper due to their prey source.
</item 20>

<item 21>
Smith Island, Maryland
Smith Island is an island on the Chesapeake Bay, on the border of Maryland and Virginia territorial waters in the United States.
</item 21>

<item 22>
Montana
Montana contains thousands of named rivers and creeks, 450 miles (720 km) of which are known for "blue-ribbon" trout fishing. Montana's water resources provide
for recreation, hydropower, crop and forage irrigation, mining, and water for human consumption. Montana is one of few geographic areas in the world whose
rivers form parts of three major watersheds (i.e. where two continental divides intersect). Its rivers feed the Pacific Ocean, the Gulf of Mexico, and Hudson
Bay. The watersheds divide at Triple Divide Peak in Glacier National Park.
</item 22>

<item 23>
Beberibe River
Beberibe River is a river located in Pernambuco, Brazil. The river rises in the city of Camaragibe from the confluence of the rivers Araçá and Pacas, and is
23.7 km long. Its drainage basin measures 81 square kilometers and includes the following cities: Recife ( 65% ), Olinda ( 21% ) and Camaragibe ( 14% ). Today,
the main tributaries are the Euclides channel, Malaria channel and Vasco da Gama channel all located in Recife metropolitan area. The Beberibe meets the
Capibaribe River near to the end of Aurora street (Recife city center) to flow into the Atlantic Ocean. The name Beberibe means "where the sugar cane grows".
</item 23>

<item 24>
List of tributaries of Catawissa Creek
Catawissa Creek is a long creek flowing into the Susquehanna River with 26 named tributaries, of which 19 are direct tributaries. The creek flows through
Luzerne, Schuylkill, and Columbia counties in Pennsylvania. The two shortest tributaries are approximately long, while the longest is about in length. The
tributaries include seventeen runs, six creeks, and three hollows (unnamed streams named after named valleys that they flow through). By length, the five
largest tributaries of Catawissa Creek are Little Catawissa Creek, Tomhicken Creek, Scotch Run, Beaver Run, and Messers Run. By watershed area, the five largest
tributaries are Tomhicken Creek, Little Catawissa Creek, Beaver Run, Scotch Run, and Messers Run.
</item 24>

<item 25>
Saint-Maurice River
The Saint-Maurice River (Atikamekw: "Tapiskwan sipi") flows North to South in central Quebec from Gouin Reservoir to empty into the Saint Lawrence River at
Trois-Rivières, in the province of Quebec, in Canada. From its source at Gouin Reservoir, located at the same latitude as the Lac Saint-Jean, the river has a
total drop of about 405 meters, to finally reach the St. Lawrence river at Trois-Rivières. The river is 563 km in length and has a drainage basin of 43,300 km²
(16,700 sq.miles). Saint-Maurice river is one of the most important tributaries of the St. Lawrence river.
</item 25>

<item 26>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 26>

<item 27>
USS Severn (1867)
The first USS "Severn" was a wooden screw sloop of war in commission in the United States Navy from 1869 to 1871. She was named for Severn River in Maryland.
</item 27>

<item 28>
A Dog's Purpose (film)
His strong spirit is reborn and reincarnated as a newborn Retriever puppy in 1961. Toby leaves his cage at a puppy mill and is found by two garbage men who plan
to sell him for their own profit. They leave to drink and Toby is spotted locked inside their pick - up truck by a young boy named Ethan and his mother, who
rescue him from the brink of death by heatstroke. After they convince Ethan's father, the dog is allowed to stay and renamed Bailey.
</item 28>

<item 29>
Angwantibo
The males mate with all available females whose territory overlaps with theirs. Copulation takes place hanging onto a branch. Gestation lasts 130 days and
births are of a single offspring. The juvenile clasps itself first to the belly of the mother and later she may park her offspring on a branch while she goes
searching for food. Within three to four months the young are weaned, at about six months it leaves its mother, and at an age of eight to ten months it becomes
fully mature. The life expectancy of angwantibos is at most 13 years.
</item 29>

<item 30>
Rudy Boesch
Boesch was born and raised in Rochester, New York, and enlisted in the United States Navy at age 17. He became a Underwater Demolition Team (UDT) Frogman in
1951, serving on two UDT Teams. He was chosen as one of the first SEALs, becoming Chief of the Boat of newly created SEAL Team TWO in 1962. Starting in 1968 and
1970, Boesch completed two combat deployments during the Vietnam War, where he earned the Bronze Star for heroic action. During that time and later, Boesch set
physical and operational standards at SEAL Team TWO. In 1987, he became Senior Enlisted Advisor for United States Special Operations Command. Designated the
"Bullfrog", the longest-serving SEAL still on active duty, Boesch achieved considerable renown within the force for his physical fitness training regimens and
his military appearance. After 45 years of continuous service, he retired from the Navy in 1990 as a Master Chief Petty Officer.
</item 30>

<item 31>
USS Catbird (AM-68)
USS "Catbird" (AM-68) was the lead ship of her class of two naval trawlers, which were operated as minesweepers by the United States Navy during World War II.
</item 31>

<item 32>
Partridge Lake (BC-Yukon)
Partridge Lake is a lake in the Yukon and British Columbia, Canada that is part of the Bering Sea drainage basin. The primary inflow, at the south, and outflow,
at the north, is the Partridge River, which flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea. A
secondary inflow, at the southwest, is Jones Creek.
</item 32>

<item 33>
Clearwater River (Quebec)
The Clearwater River (in French: Rivière à l'Eau Claire) is a river flowing on the east shore of Lake Guillaume-Delisle (formerly designated "Richmond Gulf"),
which empties into the Hudson Bay. The "Clearwater River" is located in Nunavik, in the west of the Labrador peninsula, in the administrative region of
Nord-du-Québec, in Quebec, in Canada. This river drains Clearwater Lake into Lac Guillaume-Delisle.
</item 33>

<item 34>
Dark Run
Dark Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through Union Township.
The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class D Wild Trout Waters. Eight species of
fish inhabit the stream. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the main soil is the Leck Kill soil. The stream
has several unnamed tributaries.
</item 34>

<item 35>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 35>

<item 36>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is 1,243 miles (2,000 km) long, and its largest tributary is the Snake River. Its drainage basin is roughly the size
of France and extends into seven US states and a Canadian province. The fourth - largest river in the United States by volume, the Columbia has the greatest
flow of any North American river entering the Pacific.
</item 36>

<item 37>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 37>

<item 38>
Paterson River
Paterson River, a perennial river that is part of the Hunter River catchment, is located in the Hunter and Mid North Coast regions of New South Wales,
Australia.
</item 38>

<item 39>
Eureka Marsh
Eureka Marsh ("previously known as Palco Marsh") is an area adjacent to Humboldt Bay on the coast of the Pacific Ocean in Humboldt County, California.
</item 39>

<item 40>
Picard River
The Picard River is a river in Dominica. It rises on the northern slopes of Morne Diablotins, flowing northwest to reach the Caribbean Sea at Prince Rupert Bay
on the country's northwestern coast, close to the town of Portsmouth.
</item 40>

<item 41>
Lake Ainslie
Lake Ainslie on Cape Breton Island is the largest natural freshwater lake in Nova Scotia. The Southwest Margaree River starts at the lake and empties into the
Gulf of Saint Lawrence. The lake is approximately 20 km long and averages 5 km in width.
</item 41>

<item 42>
West Branch Run
West Branch Run (also known as West Branch Little Fishing Creek ) is a tributary of Little Fishing Creek in Lycoming County and Columbia County, in
Pennsylvania, in the United States. It is approximately long and flows through Jordan Township, Lycoming County and . The area of the stream's watershed is .
The stream's only named tributary is Shingle Run. West Branch Run flows through a valley known as California Hollow, which is listed as a "locally significant
site" on the Columbia County Natural Areas Inventory. The Shoemaker Covered Bridge also crosses the stream, as does at least one other bridge in Lycoming
County.
</item 42>

<item 43>
USS Pegasus (PHM-1)
USS "Pegasus" (PHM-1) was the lead ship of her class of hydrofoils operated by the United States Navy. "Pegasus" class vessels were designed for high speed and
mobility, and carried a powerful armament for their size.
</item 43>

<item 44>
Francis Scott Key Bridge (Baltimore)
The Francis Scott Key Bridge, also known as the Outer Harbor Bridge or simply the Key Bridge, is a steel arch-shaped continuous through truss bridge spanning
the Patapsco River in Baltimore, Maryland, USA. The main span of is the third longest span of any continuous truss in the world. It is also the longest bridge
in the Baltimore area.
</item 44>

<item 45>
Bouvier Beale
Beale was born on February 13, 1922, in New York City, New York. He was the youngest son of Phelan Beale Sr. and his wife Edith Ewing Bouvier Beale (known as
"Big Edie"), daughter of his father's law partner, John Vernou Bouvier Jr. Beale grew up at Grey Gardens at 3 West End Road in the wealthy Georgica Pond
neighborhood in East Hampton on Long Island. Beale was known as "Buddy" to his friends and family. He attended Westminster School in Simsbury, Connecticut.
</item 45>

<item 46>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 46>

<item 47>
Bras d'Or Yacht Club
The Bras d'Or Yacht Club is a yacht club in Baddeck, Nova Scotia. It is located on its namesake body of water, the Bras d'Or Lakes. The club was founded in
1904. Among its founding members were Gilbert Hovey Grosvenor, H. Percy Blanchard and Arthur Williams McCurdy. The clubhouse was constructed in 1913. Longtime
member J.A. McCurdy, while serving as Lieutenant Governor of Nova Scotia, donated the McCurdy Cup to the club. This cup serves as the club championship.
Alexander Graham Bell frequently attended club functions and even composed a song about it.
</item 47>

<item 48>
Canadian Bird-class patrol vessel
The Bird-class patrol vessels were a class of patrol vessels operated by the Royal Canadian Navy (RCN) during the Cold War. The class derives its name from
large birds found in Canada and was designed by the RCN as a replacement for the remaining Second World War-era Fairmile motor launches used for coastal patrol.
</item 48>

<item 49>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 49>

<item 50>
USS Reliable (SP-352)
USS "Reliable" (SP-352) was a boat or ship which the United States Navy at least considered for service during World War I. Although she received the section
patrol number 352, no record of her characteristics or service have been found.
</item 50>
=== END ITEM id=1b2a719fb08268de ===
