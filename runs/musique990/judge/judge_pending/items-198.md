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

=== ITEM id=28dac8a8ab6d8665 ===
Gold sentences and facts:
Sentence 0: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 0.0: Martin Luther made harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 0.1: Theologians appear to agree that Martin Luther adhered to the Marian decrees of the ecumenical councils.
  Fact 0.2: Theologians appear to agree that Martin Luther adhered to the dogmas of the church.
  Fact 0.3: Martin Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 0.4: Martin Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 0.5: Special attention is given to the assertion that Martin Luther was a firm adherent of the Immaculate Conception view.
  Fact 0.6: Martin Luther was a firm adherent of the Immaculate Conception view some three hundred years before its dogmatization.
  Fact 0.7: The Immaculate Conception was dogmatized by Pope Pius IX in 1854.
  Fact 0.8: Others maintain that Martin Luther in later years changed his position on the Immaculate Conception.
  Fact 0.9: The Immaculate Conception was undefined in the Church at that time.
  Fact 0.10: Martin Luther maintained the sinlessness of Mary throughout her life.
  Fact 0.11: Early in his life, for Martin Luther the Assumption of Mary was an understood fact.
  Fact 0.12: Martin Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 0.13: Martin Luther stopped celebrating the feast of the Assumption.
  Fact 0.14: Martin Luther believed that Mary and the saints live on after death.
  Fact 0.15: Throughout his career as a priest-professor-reformer, Martin Luther preached about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 0.16: Martin Luther argued about the veneration of Mary throughout his career.
  Fact 0.17: Martin Luther taught about the veneration of Mary throughout his career.
  Fact 0.18: Martin Luther's views on Mary are intimately linked to his Christocentric theology.
  Fact 0.19: Martin Luther's views on Mary have consequences for liturgy and piety.
  Fact 0.20: Martin Luther revered Mary.
  Fact 0.21: Martin Luther criticized the "Papists" for blurring the line between high admiration of the grace of God in a human being and religious service given to another creature.
  Fact 0.22: Martin Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 0.23: Martin Luther considered the Roman Catholic practice of making intercessory requests to Mary and other departed saints to be idolatry.
  Fact 0.24: Martin Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 0.25: The sermon was preached at Wittenberg only a month before Martin Luther's death.
Sentence 1: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 1.0: There had been significant earlier attempts to reform the Catholic Church before Luther.
  Fact 1.1: Jan Hus, Peter Waldo, and John Wycliffe made earlier attempts to reform the Catholic Church.
  Fact 1.2: Martin Luther is widely acknowledged to have started the Reformation.
  Fact 1.3: Martin Luther started the Reformation with the Ninety-five Theses.
  Fact 1.4: Martin Luther began by criticising the sale of indulgences.
  Fact 1.5: Martin Luther insisted that the Pope had no authority over purgatory.
  Fact 1.6: Martin Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 1.7: The Protestant Reformation came to incorporate doctrinal changes such as complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 1.8: The Protestant Reformation came to incorporate the belief that faith in Jesus, not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 1.9: The core motivation behind the Reformation's doctrinal changes was theological.
  Fact 1.10: Many other factors played a part in the Reformation.
  Fact 1.11: The rise of nationalism was a factor in the Reformation.
  Fact 1.12: The Western Schism eroded loyalty to the Papacy.
  Fact 1.13: The perceived corruption of the Roman Curia was a factor in the Reformation.
  Fact 1.14: The impact of humanism was a factor in the Reformation.
  Fact 1.15: The new learning of the Renaissance questioned much traditional thought.
Sentence 2: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 2.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 2.1: Anhalt-Bitterfeld is a neighboring district of Wittenberg.
  Fact 2.2: Dessau-Roßlau is a neighboring district-free city of Wittenberg.
  Fact 2.3: Potsdam-Mittelmark is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.4: Teltow-Fläming is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.5: Elbe-Elster is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.6: Nordsachsen is a neighboring district of Wittenberg in the Free State of Saxony.
  Fact 2.7: The neighboring districts are listed clockwise from the west.
Sentence 3: The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
  Fact 3.0: Bernhard Lichtenberg lived from 3 December 1875 to 5 November 1943.
  Fact 3.1: Bernhard Lichtenberg was a German Roman Catholic priest.
  Fact 3.2: Bernhard Lichtenberg was a German Roman Catholic theologian.
  Fact 3.3: Bernhard Lichtenberg died while in the custody of forces of the Third Reich.
  Fact 3.4: Bernhard Lichtenberg has been awarded the title of Righteous among the Nations.
  Fact 3.5: Bernhard Lichtenberg has been beatified by the Catholic Church.

Retrieved items:
<item 1>
Florstadt
Florstadt is a town in the Wetteraukreis, in Hesse, Germany. It is located approximately 26 kilometers (16 miles) northeast of Frankfurt am Main. It received
town privileges in 2007.
</item 1>

<item 2>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 2>

<item 3>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 3>

<item 4>
Werra Viaduct, Hedemünden
The Werra viaducts near Hedemünden, Germany are two bridges crossing the valley of the river Werra. They are located in southern Lower Saxony and provide
crossings for the A 7 motorway and the Hanover-Würzburg high-speed rail line. The bridges are located 33 metres apart from each other.
</item 4>

<item 5>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 5>

<item 6>
Wölfersheim
Wölfersheim is a municipality in the Wetteraukreis in Hessen, Germany. It is located approximately 34 kilometers north of Frankfurt am Main.
</item 6>

<item 7>
Landesmuseum Württemberg
The museum's main location is the Old Castle in Stuttgart. The nearby granary and the cellar of the New Castle also contain parts of the collections as well as
Waldenbuch Castle outside of Stuttgart.
</item 7>

<item 8>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 8>

<item 9>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 9>

<item 10>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 10>
=== END ITEM id=28dac8a8ab6d8665 ===

=== ITEM id=af67a62abcd26ef2 ===
Gold sentences and facts:
Sentence 0: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 0.0: Israel is a sovereign state in Western Asia.
  Fact 0.1: Israel's Hebrew name is Yisrā'el and its Arabic name is Isrāʼīl.
  Fact 0.2: Israel is officially the State of Israel.
  Fact 0.3: The State of Israel's Hebrew name is Medīnat Yisrā'el.
  Fact 0.4: The State of Israel's Arabic name is Dawlat Isrāʼīl.
  Fact 0.5: Israel is situated in the Middle East at the southeastern shore of the Mediterranean Sea.
  Fact 0.6: Israel is situated at the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 0.7: Israel shares land borders with Lebanon to the north.
  Fact 0.8: Israel shares a land border with Syria in the northeast.
  Fact 0.9: Israel shares a land border with Jordan on the east.
  Fact 0.10: The Palestinian territories comprise the West Bank and Gaza Strip, to the east and west of Israel respectively.
  Fact 0.11: The Palestinian territories are claimed by the State of Palestine.
  Fact 0.12: The Palestinian territories are partially controlled by Israel.
  Fact 0.13: Israel shares a land border with Egypt to the southwest.
  Fact 0.14: Israel contains geographically diverse features within its relatively small area.
  Fact 0.15: Israel's financial and technology center is Tel Aviv.
  Fact 0.16: Jerusalem is Israel's self-designated capital.
  Fact 0.17: Jerusalem is the most populous individual city under Israel's governmental administration.
  Fact 0.18: Israeli sovereignty over Jerusalem is internationally unrecognized.
Sentence 1: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 1.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions.
  Fact 1.1: The four former regions of modern-day Saudi Arabia were Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 1.2: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 1.3: Ibn Saud united the four regions into a single state.
  Fact 1.4: Ibn Saud united the four regions through a series of conquests beginning in 1902.
  Fact 1.5: Ibn Saud's conquests began in 1902 with the capture of Riyadh.
  Fact 1.6: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 1.7: Saudi Arabia has since been an absolute monarchy.
  Fact 1.8: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 1.9: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 1.10: The global spread of Wahhabism is largely financed by the oil and gas trade.
  Fact 1.11: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 1.12: 'The Land of the Two Holy Mosques' refers to Al-Masjid al-Haram in Mecca and Al-Masjid an-Nabawi in Medina.
  Fact 1.13: Mecca and Medina are the two holiest places in Islam.
  Fact 1.14: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 1.15: As of 2013, 20 million of Saudi Arabia's population were Saudi nationals.
  Fact 1.16: As of 2013, 8 million of Saudi Arabia's population were foreigners.
  Fact 1.17: As of 2017, Saudi Arabia's population is 33 million.
  Fact 1.18: The state's official language is Arabic.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 2.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 2.4: Saudi Arabia's extensive coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 2.6: Most of Saudi Arabia's boundaries with the United Arab Emirates, Oman, and the Republic of Yemen are undefined.
  Fact 2.7: The exact size of Saudi Arabia remains unknown.
  Fact 2.8: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.9: The Saudi government estimate of the country's area is 2,217,949 square kilometres.
  Fact 2.10: Other reputable estimates of Saudi Arabia's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 2.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 2.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: Strangers No More is a 2010 short documentary film about a school in Tel Aviv, Israel, where children from 48 different countries and diverse backgrounds come together to learn. The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel—some with government authorization and others undocumented.
  Fact 3.0: Strangers No More is a 2010 short documentary film.
  Fact 3.1: Strangers No More is about a school in Tel Aviv, Israel.
  Fact 3.2: At the school, children from 48 different countries and diverse backgrounds come together to learn.
  Fact 3.3: The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel.
  Fact 3.4: Some of these transnational migrant workers arrived in Israel with government authorization.
  Fact 3.5: Some of these transnational migrant workers in Israel are undocumented.

Retrieved items:
<item 1>
Operation Praying Mantis
According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict
between the Persian Gulf neighbors.
</item 1>

<item 2>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 2>

<item 3>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 3>

<item 4>
Military history of the United States
The Persian Gulf War was a conflict between Iraq and a coalition force of 34 nations led by the United States. The lead up to the war began with the Iraqi
invasion of Kuwait in August 1990 which was met with immediate economic sanctions by the United Nations against Iraq. The coalition commenced hostilities in
January 1991, resulting in a decisive victory for the U.S. led coalition forces, which drove Iraqi forces out of Kuwait with minimal coalition deaths. Despite
the low death toll, over 180,000 US veterans would later be classified as "permanently disabled" according to the US Department of Veterans Affairs (see Gulf
War Syndrome). The main battles were aerial and ground combat within Iraq, Kuwait and bordering areas of Saudi Arabia. Land combat did not expand outside of the
immediate Iraq/Kuwait/Saudi border region, although the coalition bombed cities and strategic targets across Iraq, and Iraq fired missiles on Israeli and Saudi
cities.
</item 4>

<item 5>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 5>

<item 6>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 6>

<item 7>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 7>

<item 8>
Strangers No More
Strangers No More is a 2010 short documentary film about a school in Tel Aviv, Israel, where children from 48 different countries and diverse backgrounds come
together to learn. The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel—some with government
authorization and others undocumented.
</item 8>

<item 9>
Gulf War
The Gulf War (2 August 1990 -- 28 February 1991), codenamed Operation Desert Shield (2 August 1990 -- 17 January 1991) for operations leading to the buildup of
troops and defence of Saudi Arabia and Operation Desert Storm (17 January 1991 -- 28 February 1991) in its combat phase, was a war waged by coalition forces
from 35 nations led by the United States against Iraq in response to Iraq's invasion and annexation of Kuwait.
</item 9>

<item 10>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 10>
=== END ITEM id=af67a62abcd26ef2 ===
