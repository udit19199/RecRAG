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

=== ITEM id=b34b347242f165fe ===
Gold sentences and facts:
Sentence 0: "White People Renovating Houses" is the first episode in the twenty-first season of the American animated television series "South Park".
  Fact 0.0: 'White People Renovating Houses' is the first episode of the twenty-first season of the American animated television series South Park.
Sentence 1:  It is the 278th episode of the series overall, and first aired on Comedy Central in the United States on September 13, 2017.
  Fact 1.0: 'White People Renovating Houses' is the 278th episode of South Park overall.
  Fact 1.1: 'White People Renovating Houses' first aired on Comedy Central in the United States.
  Fact 1.2: 'White People Renovating Houses' first aired on September 13, 2017.
Sentence 2: The twenty-first season of the American animated sitcom "South Park" premiered on Comedy Central on September 13, 2017, and will contain ten episodes.
  Fact 2.0: The twenty-first season of South Park is an American animated sitcom.
  Fact 2.1: The twenty-first season of South Park premiered on Comedy Central on September 13, 2017.
  Fact 2.2: The twenty-first season of South Park will contain ten episodes.

Retrieved items:
<item 1>
Something Wall-Mart This Way Comes
"Something Wall-Mart This Way Comes" is the ninth episode of the eighth season of the American animated television series "South Park", and the 120th episode of
the series overall.

 It originally aired on Comedy Central in the United States on November 3, 2004.

 In the episode, a Wall-Mart is built in South Park, and the people start to get addicted to shopping from it, due to its irresistibly attractive bargains, thus
leading many businesses in South Park to close down.

 The four boys have to fight against Wall-Mart and to find a way to stop it from taking over the entire town.
</item 1>

<item 2>
South Park (season 21)
The twenty-first season of the American animated sitcom "South Park" premiered on Comedy Central on September 13, 2017, and will contain ten episodes.
</item 2>

<item 3>
Chickenlover
"Chickenlover" is the fourth episode in the second season of the American animated television series "South Park".

 The 16th episode of the series overall, it originally aired on Comedy Central in the United States on May 27, 1998.

 The episode was written by series co-creators Trey Parker and Matt Stone, along with David R. Goodman, and directed by Parker.

 In the episode, Officer Barbrady resigns as South Park's only police officer because of his illiteracy.

 Anarchy ensues, just as chickens are mysteriously being molested across South Park.

 Barbrady enlists the help of the boys to learn to read and discover who is molesting the chickens.

 Cartman, meanwhile, masquerades as a police officer.
</item 3>

<item 4>
Moho House
"Moho House" is the twenty first episode of the twenty-eighth season of the animated television series "The Simpsons", and the 617th episode of the series
overall.

 It aired in the United States on Fox on May 7, 2017.
</item 4>

<item 5>
The Simpsons (season 28)
The twenty-eighth season of the animated television series "The Simpsons" began airing on Fox in the United States on September 25, 2016, and ended on May 21,
2017.

 On May 4, 2015, Fox announced that "The Simpsons" had been renewed for season 28.
</item 5>

<item 6>
Holiday Special (South Park)
"Holiday Special" is the third episode in the twenty-first season of the American animated television series "South Park".

 The 280th episode of the series overall, it first aired on Comedy Central in the United States on September 27, 2017.
</item 6>

<item 7>
Homer Simpson, This Is Your Wife
"Homer Simpson, This Is Your Wife" is the fifteenth episode of the seventeenth season of the American animated television sitcom "The Simpsons".

 It originally aired on the Fox network in the United States on March 26, 2006, and was watched by around ten million people during that broadcast.

 In the episode, Homer signs the Simpson family up for a reality show in which the mothers of two families switch places.

 Marge gets to live with a friendly man named Charles and his perfect son, while Homer, Bart, and Lisa must spend time with Charles' strict wife Verity.
</item 7>

<item 8>
Two Weeks (The Office)
"Two Weeks" is the twenty-first episode of the fifth season of the television series "The Office", and the 93rd overall episode of the series.

 It originally aired on NBC in the United States on March 26, 2009.

 In this episode, Michael, who has given his two weeks' notice to Dunder Mifflin, tries to convince others in the office to quit and join him in starting a new
paper company.

 Meanwhile, Pam spends her day trying to put together the new photocopier and becomes frustrated with her job.
</item 8>

<item 9>
Conjoined Fetus Lady
"Conjoined Fetus Lady" is the fifth episode in the second season of the American animated television series "South Park".

 The 18th episode of the series overall, it originally aired on Comedy Central in the United States on June 3, 1998.

 The episode was written by series co-creators Trey Parker and Matt Stone, along with David R. Goodman, and directed by Parker.

 In the episode, South Park Elementary's dodgeball team travels to China to compete for the dodgeball championship, while the town of South Park pays tribute to
the school nurse, who is living with conjoined twin myslexia.
</item 9>

<item 10>
White People Renovating Houses
"White People Renovating Houses" is the first episode in the twenty-first season of the American animated television series "South Park".

 It is the 278th episode of the series overall, and first aired on Comedy Central in the United States on September 13, 2017.
</item 10>

<item 11>
South Park (season 10)
The tenth season of "South Park", an American animated television series created by Trey Parker and Matt Stone, began airing on March 22, 2006.

 The tenth season concluded after 14 episodes on November 15, 2006.

 This is the first season in which Kenny does not die and the last season featuring Isaac Hayes (the voice of Chef) as Hayes quit the show following the
backlash behind season nine's "Trapped in the Closet" episode.

 This season also had a minor controversy when the Halloween episode "Hell on Earth 2006" depicted "The Crocodile Hunter's" Steve Irwin with a stingray lodged
in his chest getting thrown out of Satan's Halloween party for not being in costume.

 Episode 2 in this season is the last one with the Braniff Airlines logo.

 All the episodes in this season were written and directed by Trey Parker.
</item 11>

<item 12>
The Simpsons Spin-Off Showcase
"The Simpsons Spin-Off Showcase" is the twenty-fourth episode of the eighth season of "The Simpsons".

 It originally aired on the Fox network in the United States on May 11, 1997.

 The episode centers on fictional pilot episodes of non-existent television series derived from "The Simpsons", and is a parody of the tendency of networks to
spin off characters from a hit series.

 As such it includes references to many different TV series.

 The first fictional spin-off is "Chief Wiggum P.I.", a cop-drama featuring Chief Wiggum and Seymour Skinner.

 The second is "The Love-matic Grampa", a sitcom featuring Moe Szyslak who receives dating advice from Abraham Simpson, whose ghost is possessing a love testing
machine.

 The final segment is "The Simpson Family Smile-Time Variety Hour", a variety show featuring the Simpson family except for Lisa, who has been replaced.
</item 12>

<item 13>
Judge Me Tender
"Judge Me Tender" is the twenty-third episode and season finale of "The Simpsons'" twenty-first season.

 The 464th episode of the series overall, it originally aired on the Fox network in the United States on May 23, 2010.

 In the episode, Moe discovers his talent for judging in competitions and is invited to appear on the show "American Idol".

 Meanwhile, Homer drives Marge crazy when he starts spending too much time at home, and Lisa tries to comfort Santa's Little Helper.
</item 13>

<item 14>
Girly Edition
"Girly Edition" is the twenty-first episode in the ninth season of the American animated television series "The Simpsons".

 It originally aired on the Fox network in the United States on April 19, 1998.

 In the episode, Lisa and Bart Simpson must co-anchor a new news program, though when Bart is seen as a more successful news anchor, Lisa becomes jealous and
seeks revenge.

 Meanwhile, in the subplot, Homer Simpson gets a monkey helper because of his laziness.

 "Girly Edition" was the first episode written by Larry Doyle and was directed by Mark Kirkland.

 Much of the subplot was inspired by the film "Monkey Shines".

 Critics gave the episode positive reviews and it was well received by Lisa's voice actress Yeardley Smith.
</item 14>

<item 15>
Finale (The Office)
"Finale" is the last episode of the American comedy television series "The Office".

 It serves as the 24th and 25th episodes of the ninth season, and the 200th and 201st episodes of the series overall.

 The episode was written by series developer and executive producer Greg Daniels and directed by Ken Kwapis, who directed the series' pilot episode.

 It originally aired on NBC on May 16, 2013, preceded by an hour-long series retrospective.
</item 15>

<item 16>
That Darn Priest
"That Darn Priest" is the season finale of the eighth season of the American sitcom "Two and a Half Men" and the final appearance of Charlie Sheen as Charlie
Harper.

 The episode is the 16th and final episode of the season, though it was meant to be the ninth to last episode, but the season was cut short due to Sheen's
problems related to drug and alcohol abuse.

 Three weeks after the episode's original airing, Sheen was officially fired from the show.

 CBS and Warner Bros. later announced that Ashton Kutcher would join the show's cast as Sheen's replacement.
</item 16>

<item 17>
The Return of Chef
"The Return of Chef" is the first episode in the tenth season of the American animated television series "South Park".

 The 140th episode of the series overall, it first aired on Comedy Central in the United States on March 22, 2006.

 The episode was the first after the departure of actor Isaac Hayes, who voiced the character Chef.

 Hayes, a Scientologist, left after a falling-out with the creators over their treatment of Scientology in the previous season's episode "Trapped in the
Closet".

 Scientology has been accused of using brainwashing techniques, and the episode portrays Chef as having been brainwashed.
</item 17>

<item 18>
Put It Down (South Park)
"Put It Down" is the second episode in the twenty-first season of the American animated television series "South Park".

 The 279th episode of the series overall, it first aired on Comedy Central in the United States on September 20, 2017.
</item 18>

<item 19>
The Squirt and the Whale
"The Squirt and the Whale" is the nineteenth episode of "The Simpsons" twenty-first season.

 The 460th episode of the series overall, it originally aired on the Fox network in the United States on April 25, 2010.

 In the episode, the Simpson family attempt to save a beached whale that washed up onshore, only for it to die.
</item 19>

<item 20>
Door to Door (Modern Family)
"Door to Door" is the fourth episode of the third season of the American sitcom "Modern Family", and the series' 52nd episode overall.

 "Door to Door" first aired on October 5, 2011, on ABC.

 The episode was written by Bill Wrubel and directed by Chris Koch.
</item 20>
=== END ITEM id=b34b347242f165fe ===

=== ITEM id=6a36dea7e719172c ===
Gold sentences and facts:
Sentence 0: Economy of India Mumbai , Maharashtra the financial center of India Currency Indian rupee ( INR ) ₹ 1 = 100 Paise Fiscal year 1 April -- 31 March Trade organisations WTO , WCO , WFTU , G - 20 and others Statistics GDP $2.848 trillion ( nominal ; 2018 est ) $10.385 trillion ( PPP ; 2018 est ) GDP rank 6th ( nominal ) 3rd ( PPP ) GDP growth 7.2 % ( Q3 , 2017 - 18 ) ( MOSPI ) GDP per capita $2,134 ( nominal ; 2018 est ) $7,783 ( PPP ; 2018 est ) GDP per capita rank 141st ( nominal ) 123rd ( PPP ) GDP by sector Agriculture : 17.32 % Industry : 29.02 % Services : 53.66 % ( 2016 est . ) Inflation ( CPI ) 4.28 % ( March 2018 ) Base borrowing rate 6.25 % ( as on 16 Mar. 2018 ) Population below poverty line 21.2 % 58 % live less than $3.10 / day ( 2011 ; World bank estimate ) Gini coefficient 33.9 ( 2013 ) Human Development Index 0.624 ( 2015 ) medium ( 131st ) Labour force 520.2 million ( 2017 ) Labour force by occupation Agriculture : 47 % Industry : 22 % Services : 31 % ( FY 2014 est . ) Unemployment 8.8 % ( 2017 ) Average net salary ₹ 82,269 / $1,284 annually ( 2016 - 17 ) Main industries Textiles chemicals food processing steel cement mining petroleum machinery software pharmaceuticals transportation equipment Ease - of - doing - business rank 100 ( 2017 ) External Exports $275.8 billion ( 2017 ) Export goods Agricultural products 13.2 % Fuels and mining products 15.7 % Manufacturers 68.4 % Others 2.7 % Main export partners European Union 17.6 % United States 16.1 % United Arab Emirates 11.5 % Hong Kong 5.1 % China 3.4 % Other 46.3 % Imports $384.3 billion ( 2017 ) Import goods Agricultural products 7.1 % Fuels and mining products 33.1 % Manufacturers 47.8 % Other 12 % Main import partners China 17 % European Union 11.3 % United States 5.7 % United Arab Emirates 5.4 % Saudi Arabia 5.2 % Other 55.5 % FDI stock Inward : $318.50 billion Outward : $144.13 billion ( 2016 ) Current account 0.7 % of GDP ( 2016 -- 17 ) Gross external debt $471.9 billion ( 31 March 2017 ) Net international investment position - $404.8 billion ( Sept. 2017 ) Public finances Public debt 67.7 % of GDP ( 2017 ) Revenues ₹ 35.41 trillion ( US $540 billion ) ( 2017 ) Expenses ₹ 46.25 trillion ( US $710 billion ) ( 2017 ) Economic aid $2.68 billion ( 2016 ) Credit rating Standard & Poor 's : BBB − ( Domestic ) BBB − ( Foreign ) BBB+ ( T&C Assessment ) Outlook : Stable Moody 's : Baa2 Outlook : Stable Fitch : BBB − Outlook : Stable Foreign reserves $426.082 billion ( 13 April 2018 ) ( 8th ) Main data source : CIA World Fact Book All values , unless otherwise stated , are in US dollars .
  Fact 0.0: Mumbai, Maharashtra is the financial center of India.
  Fact 0.1: The currency of India is the Indian rupee (INR).
  Fact 0.2: 1 rupee equals 100 paise.
  Fact 0.3: India's fiscal year runs from 1 April to 31 March.
  Fact 0.4: India's trade organisations include WTO, WCO, WFTU, G-20 and others.
  Fact 0.5: India's nominal GDP is $2.848 trillion (2018 estimate).
  Fact 0.6: India's PPP GDP is $10.385 trillion (2018 estimate).
  Fact 0.7: India's nominal GDP rank is 6th.
  Fact 0.8: India's PPP GDP rank is 3rd.
  Fact 0.9: India's GDP growth is 7.2% (Q3, 2017-18), per MOSPI.
  Fact 0.10: India's nominal GDP per capita is $2,134 (2018 estimate).
  Fact 0.11: India's PPP GDP per capita is $7,783 (2018 estimate).
  Fact 0.12: India's nominal GDP per capita rank is 141st.
  Fact 0.13: India's PPP GDP per capita rank is 123rd.
  Fact 0.14: Agriculture makes up 17.32% of India's GDP by sector (2016 estimate).
  Fact 0.15: Industry makes up 29.02% of India's GDP by sector (2016 estimate).
  Fact 0.16: Services make up 53.66% of India's GDP by sector (2016 estimate).
  Fact 0.17: India's CPI inflation is 4.28% (March 2018).
  Fact 0.18: India's base borrowing rate is 6.25% (as on 16 March 2018).
  Fact 0.19: 21.2% of India's population is below the poverty line.
  Fact 0.20: 58% of India's population lives on less than $3.10 per day (2011, World Bank estimate).
  Fact 0.21: India's Gini coefficient is 33.9 (2013).
  Fact 0.22: India's Human Development Index is 0.624 (2015), rated medium and ranked 131st.
  Fact 0.23: India's labour force is 520.2 million (2017).
  Fact 0.24: Agriculture accounts for 47% of India's labour force by occupation (FY 2014 estimate).
  Fact 0.25: Industry accounts for 22% of India's labour force by occupation (FY 2014 estimate).
  Fact 0.26: Services account for 31% of India's labour force by occupation (FY 2014 estimate).
  Fact 0.27: India's unemployment rate is 8.8% (2017).
  Fact 0.28: India's average net salary is ₹82,269 or $1,284 annually (2016-17).
  Fact 0.29: Main industries in India include textiles, chemicals, food processing, steel, cement, mining, petroleum, machinery, software, pharmaceuticals and transportation equipment.
  Fact 0.30: India's ease-of-doing-business rank is 100 (2017).
  Fact 0.31: India's exports are $275.8 billion (2017).
  Fact 0.32: Agricultural products make up 13.2% of India's export goods.
  Fact 0.33: Fuels and mining products make up 15.7% of India's export goods.
  Fact 0.34: Manufacturers make up 68.4% of India's export goods.
  Fact 0.35: Other export goods make up 2.7% of India's exports.
  Fact 0.36: The European Union is 17.6% of India's main export partners.
  Fact 0.37: The United States is 16.1% of India's main export partners.
  Fact 0.38: The United Arab Emirates is 11.5% of India's main export partners.
  Fact 0.39: Hong Kong is 5.1% of India's main export partners.
  Fact 0.40: China is 3.4% of India's main export partners.
  Fact 0.41: Other export partners make up 46.3% of India's exports.
  Fact 0.42: India's imports are $384.3 billion (2017).
  Fact 0.43: Agricultural products make up 7.1% of India's import goods.
  Fact 0.44: Fuels and mining products make up 33.1% of India's import goods.
  Fact 0.45: Manufacturers make up 47.8% of India's import goods.
  Fact 0.46: Other import goods make up 12% of India's imports.
  Fact 0.47: China is 17% of India's main import partners.
  Fact 0.48: The European Union is 11.3% of India's main import partners.
  Fact 0.49: The United States is 5.7% of India's main import partners.
  Fact 0.50: The United Arab Emirates is 5.4% of India's main import partners.
  Fact 0.51: Saudi Arabia is 5.2% of India's main import partners.
  Fact 0.52: Other import partners make up 55.5% of India's imports.
  Fact 0.53: India's inward FDI stock is $318.50 billion (2016).
  Fact 0.54: India's outward FDI stock is $144.13 billion (2016).
  Fact 0.55: India's current account is 0.7% of GDP (2016-17).
  Fact 0.56: India's gross external debt is $471.9 billion (31 March 2017).
  Fact 0.57: India's net international investment position is -$404.8 billion (Sept. 2017).
  Fact 0.58: India's public debt is 67.7% of GDP (2017).
  Fact 0.59: India's public revenues are ₹35.41 trillion, or US$540 billion (2017).
  Fact 0.60: India's public expenses are ₹46.25 trillion, or US$710 billion (2017).
  Fact 0.61: India's economic aid is $2.68 billion (2016).
  Fact 0.62: Standard & Poor's gives India a BBB- domestic credit rating.
  Fact 0.63: Standard & Poor's gives India a BBB- foreign credit rating.
  Fact 0.64: Standard & Poor's gives India a BBB+ T&C assessment.
  Fact 0.65: Standard & Poor's outlook for India is stable.
  Fact 0.66: Moody's gives India a Baa2 rating with a stable outlook.
  Fact 0.67: Fitch gives India a BBB- rating with a stable outlook.
  Fact 0.68: India's foreign reserves are $426.082 billion (13 April 2018), ranked 8th.
  Fact 0.69: The main data source for these figures is the CIA World Fact Book.
  Fact 0.70: All values, unless otherwise stated, are in US dollars.
Sentence 1: India has one of the fastest growing service sectors in the world with an annual growth rate above 9 % since 2001 , which contributed to 57 % of GDP in 2012 -- 13 . India has become a major exporter of IT services , Business Process Outsourcing ( BPO ) services , and software services with $154 billion revenue in FY 2017 . This is the fastest - growing part of the economy . The IT industry continues to be the largest private - sector employer in India . India is the third - largest start - up hub in the world with over 3,100 technology start - ups in 2014 -- 15 The agricultural sector is the largest employer in India 's economy but contributes to a declining share of its GDP ( 17 % in 2013 -- 14 ) . India ranks second worldwide in farm output . The industry ( manufacturing ) sector has held a steady share of its economic contribution ( 26 % of GDP in 2013 -- 14 ) . The Indian automobile industry is one of the largest in the world with an annual production of 21.48 million vehicles ( mostly two and three - wheelers ) in 2013 -- 14 . India had $600 billion worth of retail market in 2015 and one of world 's fastest growing e-commerce markets .
  Fact 1.0: India has one of the fastest growing service sectors in the world.
  Fact 1.1: India's service sector has grown at an annual rate above 9% since 2001.
  Fact 1.2: India's service sector contributed 57% of GDP in 2012-13.
  Fact 1.3: India has become a major exporter of IT services, Business Process Outsourcing (BPO) services and software services.
  Fact 1.4: India's IT, BPO and software services exports had $154 billion in revenue in FY 2017.
  Fact 1.5: The IT and services export part of the economy is the fastest-growing part of the economy.
  Fact 1.6: The IT industry is the largest private-sector employer in India.
  Fact 1.7: India is the third-largest start-up hub in the world.
  Fact 1.8: India had over 3,100 technology start-ups in 2014-15.
  Fact 1.9: The agricultural sector is the largest employer in India's economy.
  Fact 1.10: Agriculture's share of India's GDP is declining, at 17% in 2013-14.
  Fact 1.11: India ranks second worldwide in farm output.
  Fact 1.12: The industry (manufacturing) sector has held a steady share of India's economic contribution, at 26% of GDP in 2013-14.
  Fact 1.13: The Indian automobile industry is one of the largest in the world.
  Fact 1.14: The Indian automobile industry produced 21.48 million vehicles in 2013-14, mostly two- and three-wheelers.
  Fact 1.15: India had a $600 billion retail market in 2015.
  Fact 1.16: India has one of the world's fastest growing e-commerce markets.
Sentence 2: India ranks second worldwide in farm output . Agriculture and allied sectors like forestry , logging and fishing accounted for 17 % of the GDP and employed 49 % of its total workforce in 2014 . Agriculture accounted for 23 % of GDP , and employed 59 % of the country 's total workforce in 2016 . As the Indian economy has diversified and grown , agriculture 's contribution to GDP has steadily declined from 1951 to 2011 , yet it is still the country 's largest employment source and a significant piece of its overall socio - economic development . Crop - yield - per - unit - area of all crops has grown since 1950 , due to the special emphasis placed on agriculture in the five - year plans and steady improvements in irrigation , technology , application of modern agricultural practices and provision of agricultural credit and subsidies since the Green Revolution in India . However , international comparisons reveal the average yield in India is generally 30 % to 50 % of the highest average yield in the world . The states of Uttar Pradesh , Punjab , Haryana , Madhya Pradesh , Andhra Pradesh , Telangana , Bihar , West Bengal , Gujarat and Maharashtra are key contributors to Indian agriculture .
  Fact 2.0: India ranks second worldwide in farm output.
  Fact 2.1: Agriculture and allied sectors, such as forestry, logging and fishing, accounted for 17% of India's GDP in 2014.
  Fact 2.2: Agriculture and allied sectors employed 49% of India's total workforce in 2014.
  Fact 2.3: Agriculture accounted for 23% of India's GDP in 2016.
  Fact 2.4: Agriculture employed 59% of India's total workforce in 2016.
  Fact 2.5: Agriculture's contribution to India's GDP has steadily declined from 1951 to 2011.
  Fact 2.6: Agriculture is still the country's largest employment source.
  Fact 2.7: Agriculture is a significant piece of India's overall socio-economic development.
  Fact 2.8: Crop yield per unit area of all crops in India has grown since 1950.
  Fact 2.9: Crop yield growth in India is due to the special emphasis on agriculture in the five-year plans.
  Fact 2.10: Crop yield growth in India is due to steady improvements in irrigation and technology.
  Fact 2.11: Crop yield growth in India is due to application of modern agricultural practices.
  Fact 2.12: Crop yield growth in India is due to provision of agricultural credit and subsidies since the Green Revolution.
  Fact 2.13: International comparisons reveal that the average yield in India is generally 30% to 50% of the highest average yield in the world.
  Fact 2.14: Uttar Pradesh, Punjab, Haryana, Madhya Pradesh, Andhra Pradesh, Telangana, Bihar, West Bengal, Gujarat and Maharashtra are key contributors to Indian agriculture.

Retrieved items:
<item 1>
Economy of India
Agriculture and allied sectors like forestry , logging and fishing accounted for 17 % of the GDP and employed 49 % of its total workforce in 2014 . Agriculture
accounted for 23 % of GDP , and employed 59 % of the country 's total workforce in 2016 . As the Indian economy has diversified and grown , agriculture 's
contribution to GDP has steadily declined from 1951 to 2011 , yet it is still the country 's largest employment source and a significant piece of its overall
socio - economic development . Crop - yield - per - unit - area of all crops has grown since 1950 , due to the special emphasis placed on agriculture in the
five - year plans and steady improvements in irrigation , technology , application of modern agricultural practices and provision of agricultural credit and
subsidies since the Green Revolution in India . However , international comparisons reveal the average yield in India is generally 30 % to 50 % of the highest
average yield in the world . The states of Uttar Pradesh , Punjab , Haryana , Madhya Pradesh , Andhra Pradesh , Telangana , Bihar , West Bengal , Gujarat and
Maharashtra are key contributors to Indian agriculture .
</item 1>

<item 2>
Agriculture in India
India 's integration into the global economy has been accompanied by impressive economic growth that has brought significant economic and social benefits to the
country . Nevertheless , disparities in income and human development are on the rise . Preliminary estimates suggest that in 2009 - 10 the combined all India
poverty rate was 32 % compared to 37 % in 2004 - 05 . Going forward , it will be essential for India to build a productive , competitive , and diversified
agricultural sector and facilitate rural , non-farm entrepreneurship and employment . Encouraging policies that promote competition in agricultural marketing
will ensure that farmers receive better prices . '' -- World Bank : `` India Country Overview 2011 '' A 2003 analysis of India 's agricultural growth from 1970
to 2001 by the Food and Agriculture Organisation identified systemic problems in Indian agriculture .
</item 2>

<item 3>
Agriculture in India
The Indian farmer receives just 10 % to 23 % of the price the Indian consumer pays for exactly the same produce , the difference going to losses ,
inefficiencies and middlemen . Farmers in developed economies of Europe and the United States receive 64 % to 81 % . Productivity ( edit ) Although India has
attained self - sufficiency in food staples , the productivity of its farms is below that of Brazil , the United States , France and other nations . Indian
wheat farms , for example , produce about a third of the wheat per hectare per year compared to farms in France . Rice productivity in India was less than half
that of China . Other staples productivity in India is similarly low . Indian total factor productivity growth remains below 2 % per annum ; in contrast , China
's total factor productivity growths is about 6 % per annum , even though China also has smallholding farmers . Several studies suggest India could eradicate
its hunger and malnutrition and be a major source of food for the world by achieving productivity comparable with other countries . By contrast , Indian farms
in some regions post the best yields , for sugarcane , cassava and tea crops .
</item 3>

<item 4>
Agriculture in India
Amul : an integrated dairy with milk processing plant in Gujarat state . India has some of the world 's best agricultural yields in its tea plantations . A tea
estate in Kerala state . As of 2011 , India had a large and diverse agricultural sector , accounting , on average , for about 16 % of GDP and 10 % of export
earnings . India 's arable land area of 159.7 million hectares ( 394.6 million acres ) is the second largest in the world , after the United States . Its gross
irrigated crop area of 82.6 million hectares ( 215.6 million acres ) is the largest in the world . India is among the top three global producers of many crops ,
including wheat , rice , pulses , cotton , peanuts , fruits and vegetables . Worldwide , as of 2011 , India had the largest herds of buffalo and cattle , is the
largest producer of milk and has one of the largest and fastest growing poultry industries . Major crops and yields ( edit ) The following table presents the 20
most important agricultural products in India , by economic value , in 2009 .
</item 4>

<item 5>
Agriculture in India
Illiteracy , general socio - economic backwardness , slow progress in implementing land reforms and inadequate or inefficient finance and marketing services for
farm produce . Inconsistent government policy . Agricultural subsidies and taxes are often changed without notice for short term political ends . Irrigation
facilities are inadequate , as revealed by the fact that only 52.6 % of the land was irrigated in 2003 -- 04 , which result in farmers still being dependent on
rainfall , specifically the monsoon season . A good monsoon results in a robust growth for the economy , while a poor monsoon leads to a sluggish growth . Farm
credit is regulated by NABARD , which is the statutory apex agent for rural development in the subcontinent . At the same time , over-pumping made possible by
subsidised electric power is leading to an alarming drop in aquifer levels . A third of all food that is produced rots due to inefficient supply chains and the
use of the `` Walmart model '' to improve efficiency is blocked by laws against foreign investment in the retail sector .
</item 5>

<item 6>
Economy of India
The strong efforts taken by the Department of Industrial Policy and Promotion ( DIPP ) to boost ease of doing business rankings at the state level is said to
impact the overall rankings of India . Sectors Percent labour employment in India by economic sectors ( 2010 ) . Contribution to GDP of India by economic
sectors of Indian economy have evolved between 1951 and 2013 , as its economy has diversified and developed . Historically , India has classified and tracked
its economy and GDP in three sectors : agriculture , industry and services . Agriculture includes crops , horticulture , milk and animal husbandry , aquaculture
, fishing , sericulture , aviculture , forestry and related activities . Industry includes various manufacturing sub-sectors . India 's definition of services
sector includes its construction , retail , software , IT , communications , hospitality , infrastructure operations , education , health care , banking and
insurance , and many other economic activities . Agriculture Rice fields near Puri , Odisha on India 's east coast Main articles : Agriculture in India ,
Forestry in India , Animal husbandry in India , Fishing in India , and Natural resources in India India ranks second worldwide in farm output .
</item 6>

<item 7>
Agriculture in India
Traditional farms have some of the lowest per capita productivities and farmer incomes . Since 2002 , India has become the world 's largest manufacturer of
tractors with 29 % of world 's output in 2013 ; it is also the world 's largest tractor market . Above a tractor in use in north India . `` Slow agricultural
growth is a concern for policymakers as some two - thirds of India 's people depend on rural employment for a living . Current agricultural practices are
neither economically nor environmentally sustainable and India 's yields for many agricultural commodities are low . Poorly maintained irrigation systems and
almost universal lack of good extension services are among the factors responsible . Farmers ' access to markets is hampered by poor roads , rudimentary market
infrastructure , and excessive regulation . '' -- World Bank : `` India Country Overview 2008 '' `` With a population of just over 1.2 billion , India is the
world 's largest democracy . In the past decade , the country has witnessed accelerated economic growth , emerged as a global player with the world 's fourth
largest economy in purchasing power parity terms , and made progress towards achieving most of the Millennium Development Goals .
</item 7>

<item 8>
Agriculture in India
India 's agricultural economy is undergoing structural changes . Between 1970 and 2011 , the GDP share of agriculture has fallen from 43 % to 16 % . This is n't
because of reduced importance of agriculture or a consequence of agricultural policy . This is largely because of the rapid economic growth in services ,
industrial output , and non-agricultural sectors in India between 2000 and 2010 . Agricultural scientist MS Swaminathan has played a vital role in the green
revolution . In 2013 NDTV awarded him as 25 living legend of India for outstanding contribution to agriculture and making India a food sovereign country . An
irrigation canal in Gujarat . Irrigation contributes significantly to agriculture in India . Two states , Sikkim and Kerala have planned to shift fully to
organic farming by 2015 and 2016 respectively . Irrigation ( edit ) Main article : Irrigation in India Indian irrigation infrastructure includes a network of
major and minor canals from rivers , groundwater well - based systems , tanks , and other rainwater harvesting projects for agricultural activities . Of these ,
the groundwater system is the largest .
</item 8>

<item 9>
Agriculture in India
Agriculture in India - Wikipedia Agriculture in India Jump to : navigation , search It has been suggested that Farming systems in India be merged into this
article . ( Discuss ) Proposed since July 2016 . Major crops by regions of India . Agriculture has a significant role in the socio - economic cotton of India .
Here Sikh farmers are deploying a tractor and cane crusher to produce and distribute free cane juice at a festival . Several festivals relate to agriculture in
India . Holi -- the festival of colours is celebrated across north India as the coming of spring . It is celebrated with bonfires , meeting friends and
strangers , playful painting each other with colours . Farms in rural India . Most farms in India are small plots such as in this image . A vegetable farm in
Himachal Pradesh state . The history of Agriculture in India dates back to Indus Valley Civilization Era and even before that in some parts of Southern India .
Today , India ranks second worldwide in farm output . Agriculture and allied sectors like forestry and fisheries accounted for 13.7 % of the GDP ( gross
domestic product ) in 2013 , about 50 % of the workforce .
</item 9>

<item 10>
Economy of India
Employment See also : Labour in India , Indian labour law , Child labour in India , and Unemployment in India Agricultural and allied sectors accounted for
about 52.1 % of the total workforce in 2009 -- 10 . While agriculture employment has fallen over time in percentage of labour employed , services which includes
construction and infrastructure have seen a steady growth accounting for 20.3 % of employment in 2012 -- 13 . Of the total workforce , 7 % is in the organised
sector , two - thirds of which are in the government - controlled public sector . About 51.2 % of the workforce in India is self - employed . According to a
2005 -- 06 survey , there is a gender gap in employment and salaries . In rural areas , both men and women are primarily self - employed , mostly in agriculture
. In urban areas , salaried work was the largest source of employment for both men and women in 2006 . Unemployment in India is characterised by chronic (
disguised ) unemployment .
</item 10>

<item 11>
Economy of India
India exports several agriculture products , such as Basmati rice , wheat , cereals , spices , fresh fruits , dry fruits , buffalo beef meat , cotton , tea ,
coffee and other cash crops particularly to the Middle East , Southeast and East Asian countries . About 10 percent of its export earnings come from this trade
. Industry Industry accounts for 26 % of GDP and employs 22 % of the total workforce . According to the World Bank , India 's industrial manufacturing GDP
output in 2015 was 6th largest in the world on current US dollar basis ( $559 billion ) , and 9th largest on inflation - adjusted constant 2005 US dollar basis
( $197.1 billion ) . The industrial sector underwent significant changes due to the 1991 economic reforms , which removed import restrictions , brought in
foreign competition , led to the privatisation of certain government - owned public - sector industries , liberalised the foreign direct investment ( FDI )
regime , improved infrastructure and led to an expansion in the production of fast - moving consumer goods . Post-liberalisation , the Indian private sector was
faced with increasing domestic and foreign competition , including the threat of cheaper Chinese imports .
</item 11>

<item 12>
Agriculture in India
The Indian food distribution system is highly inefficient . Movement of agricultural produce is heavily regulated , with inter-state and even inter-district
restrictions on marketing and movement of agricultural goods . One study suggests Indian agricultural policy should best focus on improving rural infrastructure
primarily in the form of irrigation and flood control infrastructure , knowledge transfer of better yielding and more disease resistant seeds . Additionally ,
cold storage , hygienic food packaging and efficient modern retail to reduce waste can improve output and rural incomes . The low productivity in India is a
result of the following factors : The average size of land holdings is very small ( less than 2 hectares ) and is subject to fragmentation due to land ceiling
acts , and in some cases , family disputes . Such small holdings are often over-manned , resulting in disguised unemployment and low productivity of labour .
Some reports claim smallholder farming may not be cause of poor productivity , since the productivity is higher in China and many developing economies even
though China smallholder farmers constitute over 97 % of its farming population .
</item 12>

<item 13>
Agriculture in India
Bihar Peasant Life . Bengal Secretariat Press , Calcutta . References ( edit ) Jump up ^ https://books.google.com/books?id=pU6dCgAAQBAJ&pg=PA96 Jump up ^
Agriculture 's share in GDP declines to 13.7 % in 2012 - 13 Jump up ^ `` CIA Factbook : India '' . CIA Factbook . Central Intelligence Agency . Archived from
the original on 11 June 2008 . Retrieved 2008 - 06 - 10 . Jump up ^ Staff , India Brand Equity Foundation Agriculture and Food in India Accessed 7 May 2013 ^
Jump up to : India 's Agricultural Exports Climb to Record High , United States Department of Agriculture ( 2014 ) Jump up ^
http://www.ibef.org/exports/agriculture-and-food-industry-india.aspx Jump up ^ http://www.agriexam.com/?m=1 ^ Jump up to : `` FAOSTAT , 2010 data '' .
Faostat.fao.org . Retrieved 2011 - 09 - 17 .
</item 13>

<item 14>
Agriculture in India
U.S. Library of Congress . Government of India , Ministry of Agriculture , Department of Agriculture & Cooperation website Indian Council for Agricultural
Research Home Page . Website of The Indian Farmers Association Commodity Research , Food and Agribusiness , Commodity News and Analysis ( in English ) ( based
in India ) Agriculture Commodity Market News - Agri Commodity News , Rates , Daily Trading Prices , The Trade News Agency NNS - Daily commodity prices of
Agricultural and Agri based Commodities from different Markets of India . Indian Agriculture Industry business - to - business ( b2b ) News and Directory ( in
English ) ( based in India ) Principal crops of India and problems with Indian agriculture A collection of statistics ( from India Statistical Report , 2011 )
along with sections of this Wikipedia article and YouTube videos . Brighter Green Policy Paper : Veg or NonVeg , India at a Crossroads A December 2011 policy
paper analysing the forces behind the rising consumption and production of meat , eggs , and dairy products in India , and the effects on India 's people ,
environment , animals , and the global climate . `` India 's farmers start to mechanize amid a labor shortage , increasing productivity .
</item 14>

<item 15>
Agriculture in India
The economic contribution of agriculture to India 's GDP is steadily declining with the country 's broad - based economic growth . Still , agriculture is
demographically the broadest economic sector and plays a significant role in the overall socio - economic fabric of India . India exported $38 billion worth of
agricultural products in 2013 , making it the seventh largest agricultural exporter worldwide and the sixth largest net exporter . Most of its agriculture
exports serve developing and least developed nations . Indian agricultural / horticultural and processed foods are exported to more than 120 countries ,
primarily in the Middle East , Southeast Asia , SAARC countries , the EU and the United States .
</item 15>

<item 16>
Economy of India
India will soon have the largest and youngest workforce the world has ever seen . At the same time , the country is in the midst of a massive wave of
urbanization as some 10 million people move to towns and cities each year in search of jobs and opportunity . It is the largest rural - urban migration of this
century . Massive investments will be needed to create the jobs , housing , and infrastructure to meet soaring aspirations and make towns and cities more
livable and green . -- World Bank : India Country Overview 2013 Agriculture Main article : Agriculture in India Agriculture is an important part of the Indian
economy . At around 1,530,000 square kilometres ( 590,000 sq mi ) , India has the second - largest amount of arable land , after the US , with 52 % of total
land under cultivation . Although the total land area of the country is only slightly more than one third of China or the US , India 's arable land is
marginally smaller than that of the US , and marginally larger than that of China . However , agricultural output lags far behind its potential . The low
productivity in India is a result of several factors .
</item 16>

<item 17>
Agriculture in India
The ICAR is the apex body in agriculture and related allied fields , including research and education . The Union Minister of Agriculture is the president of
the ICAR . The Indian Agricultural Statistics Research Institute develops new techniques for the design of agricultural experiments , analyses data in
agriculture , and specialises in statistical techniques for animal and plant breeding . Recently the government of India has set up the Farmers Commission to
completely evaluate the agriculture programme . Its recommendations have had a mixed reception . In November 2011 , India announced major reforms in organised
retail . These reforms would include logistics and retail of agricultural produce . The announcement led to major political controversy . The reforms were
placed on hold by the government in December 2011 . In the summer of 2012 , the subsidised electricity for pumping , which has caused an alarming drop in
aquifer levels , put additional strain on the country 's electrical grid due to a 19 % drop in monsoon rains and may have contributed to a blackout across much
of the country . In response the state of Bihar offered farmers over $100 million in subsidised diesel to operate their pumps . In 2015 , Narendra Modi
announced to double farmer 's income by 2022 .
</item 17>

<item 18>
Agriculture in India
India ranked in the world 's five largest producers of over 80 % of agricultural produce items , including many cash crops such as coffee and cotton , in 2010 .
India is one of the world 's five largest producers of livestock and poultry meat , with one of the fastest growth rates , as of 2011 . One report from 2008
claimed India 's population is growing faster than its ability to produce rice and wheat . Other recent studies claim India can easily feed its growing
population , plus produce wheat and rice for global exports , if it can reduce food staple spoilage , improve its infrastructure and raise its farm productivity
to those achieved by other developing countries such as Brazil and China . In fiscal year ending June 2011 , with a normal monsoon season , Indian agriculture
accomplished an all - time record production of 85.9 million tonnes of wheat , a 6.4 % increase from a year earlier . Rice output in India hit a new record at
95.3 million tonnes , a 7 % increase from the year earlier . Lentils and many other food staples production also increased year over year .
</item 18>

<item 19>
Agriculture in India
For food staples , the annual growth rate in production during the six - year segments 1970 - 76 , 1976 -- 82 , 1982 -- 88 , 1988 -- 1994 , 1994 - 2000 were
found to be respectively 2.5 , 2.5 , 3.0 , 2.6 , and 1.8 % per annum . Corresponding analyses for the index of total agricultural production show a similar
pattern , with the growth rate for 1994 - 2000 attaining only 1.5 % per annum . Infrastructure ( edit ) India has very poor rural roads affecting timely supply
of inputs and timely transfer of outputs from Indian farms . Irrigation systems are inadequate , leading to crop failures in some parts of the country because
of lack of water . In other areas regional floods , poor seed quality and inefficient farming practices , lack of cold storage and harvest spoilage cause over
30 % of farmer 's produce going to waste , lack of organised retail and competing buyers thereby limiting Indian farmer 's ability to sell the surplus and
commercial crops .
</item 19>

<item 20>
Agriculture in India
Contents ( hide ) 1 Overview 2 History 2.1 Agriculture and colonialism 2.2 Indian agriculture after independence 3 Irrigation 4 Output 4.1 Major crops and
yields 4.2 Horticulture 4.3 Organic Agriculture 5 Problems 5.1 Infrastructure 5.2 Productivity 5.3 Farmer suicides 5.4 Diversion of agricultural land for non
agricultural purpose 6 Initiatives 7 Maps 8 See also 9 Bibliography 10 References 11 Further reading 12 External links Overview ( edit ) Rice Paddy Fields in
Tamil Nadu As per the 2010 FAO world agriculture statistics India is the world 's largest producer of many fresh fruits and vegetables , milk , major spices ,
select fibrous crops such as jute , staples such as millets and castor oil seed . India is the second largest producer of wheat and rice , the world 's major
food staples . India is the world 's second or third largest producer of several dry fruits , agriculture - based textile raw materials , roots and tuber crops
, pulses , farmed fish , eggs , coconut , sugarcane and numerous vegetables .
</item 20>
=== END ITEM id=6a36dea7e719172c ===

=== ITEM id=9486f5ffd82ba751 ===
Gold sentences and facts:
Sentence 0: The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the Archdiocese of Birmingham and province of the Catholic Church in Great Britain and is dedicated to Saint Chad of Mercia.
  Fact 0.0: The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the Archdiocese of Birmingham.
  Fact 0.1: The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the province of the Catholic Church in Great Britain.
  Fact 0.2: The Metropolitan Cathedral Church and Basilica of Saint Chad is dedicated to Saint Chad of Mercia.
Sentence 1:  Built by Augustus Welby Pugin and substantially complete by 1841, St Chad's is one of the first four Catholic churches that were constructed after the English Reformation and raised to cathedral status in 1852.
  Fact 1.0: St Chad's was built by Augustus Welby Pugin.
  Fact 1.1: St Chad's was substantially complete by 1841.
  Fact 1.2: St Chad's is one of the first four Catholic churches constructed after the English Reformation.
  Fact 1.3: St Chad's was raised to cathedral status in 1852.
Sentence 2: Chelmsford Cathedral in the city of Chelmsford, Essex, England, is dedicated to St Mary the Virgin, St Peter and St Cedd.
  Fact 2.0: Chelmsford Cathedral is in the city of Chelmsford, Essex, England.
  Fact 2.1: Chelmsford Cathedral is dedicated to St Mary the Virgin.
  Fact 2.2: Chelmsford Cathedral is dedicated to St Peter.
  Fact 2.3: Chelmsford Cathedral is dedicated to St Cedd.
Sentence 3:  It became a cathedral when the Anglican Diocese of Chelmsford was created in 1914 and is the seat of the Bishop of Chelmsford.
  Fact 3.0: Chelmsford Cathedral became a cathedral when the Anglican Diocese of Chelmsford was created in 1914.
  Fact 3.1: Chelmsford Cathedral is the seat of the Bishop of Chelmsford.

Retrieved items:
<item 1>
Minster (church)
Minster is an honorific title given to particular churches in England, most famously York Minster in York, Westminster in London and Southwell Minster in
Southwell.

 The term "minster" is first found in royal foundation charters of the 7th century.

 Although it corresponds to the Latin "monasterium" or monastery, it then designated any settlement of clergy living a communal life and endowed by charter with
the obligation of maintaining the daily office of prayer.

 Widespread in 10th-century Anglo-Saxon England, minsters declined in importance with the systematic introduction of parishes and parish churches from the 11th
century onwards.

 It continued as a title of dignity in later medieval England, for instances where a cathedral, monastery, collegiate church or parish church had originated
with an Anglo-Saxon foundation.

 Eventually a minster came to refer more generally to "any large or important church, especially a collegiate or cathedral church".

 In the 21st century, the Church of England has designated additional minsters by bestowing the status on existing parish churches.
</item 1>

<item 2>
Michael Yorke
Michael Leslie Yorke was an Anglican priest in the last decades of the 20th century and the first years of the 21st.

 He was born on 25 March 1939 and educated at Midhurst Grammar School and Magdalene College, Cambridge.

 Ordained in 1965 his first post was a curacy at Croydon Parish Church after which he served as Succentor, Precentor and Chaplain at Chelmsford Cathedral.

 Following this he was Rector of Hadstock, a Canon Residentiary at Chelmsford Cathedral, Vicar of St Margaret’s with St Nicholas, King’s Lynn and Provost of
Portsmouth Cathedral.

 In 1999 he became Dean of Lichfield, and is now in retirement as Dean Emeritus.
</item 2>

<item 3>
Guildford Cathedral
The Cathedral Church of the Holy Spirit, Guildford is the Anglican cathedral at Guildford, Surrey, England.

 The Lord Onslow donated the land on which the Cathedral was built with a covenant for this purpose.

 Designed by Sir Edward Maufe and built between 1936 and 1961, it is the seat of the Diocese of Guildford.
</item 3>

<item 4>
La Belle Iron Works
La Belle Iron Works, also known as La Belle Cut Nail Works, is a historic factory complex and national historic district located at Wheeling, Ohio County, West
Virginia.

 The district includes four contributing buildings; three Italianate style brick buildings dated to the founding of the company in 1852, and a tin plate mill
built 1894-1897.

 After 1902, the buildings were combined under a single roof, although the truss systems date to different periods achieving the configuration visible today.

 When listed in 1997, it was known as the "La Belle Cut Nail Plant, The Largest in the World, Wheeling Corrugating Company, A Division of Wheeling Pittsburgh
Steel Corporation."

 The cut nail machinery still in use by La Belle dates to 1852 and the 1860s.

 The machinery at La Belle along with the different processes were documented by the Historic American Buildings Survey team during the summer of 1990.
</item 4>

<item 5>
Lincoln Cathedral
Lincoln Cathedral or the Cathedral Church of the Blessed Virgin Mary of Lincoln, and sometimes St. Mary's Cathedral in Lincoln, England is the seat of the
Anglican bishop.

 Building commenced in 1088 and continued in several phases throughout the medieval period.

 It was the tallest building in the world for 238 years (1311–1549), and the first building to hold that title after the Great Pyramid of Giza.

 The central spire collapsed in 1549 and was not rebuilt.

 The cathedral is the third largest in Britain (in floor area) after St Paul's and York Minster, being 484 by .

 It is highly regarded by architectural scholars; the eminent Victorian writer John Ruskin declared: "I have always held... that the cathedral of Lincoln is out
and out the most precious piece of architecture in the British Isles and roughly speaking worth any two other cathedrals we have."
</item 5>

<item 6>
St Philip's Cathedral, Birmingham
The Cathedral Church of Saint Philip is the Church of England cathedral and the seat of the Bishop of Birmingham.

 Built as a parish church and consecrated in 1715, St Philip's became the cathedral of the newly formed Diocese of Birmingham in 1905.

 St Philip's was built in the early 18th century in the Baroque style by Thomas Archer and is located on Colmore Row, Birmingham, England.

 The cathedral is a Grade I listed building.

 St Philip's is the third smallest cathedral in England after Derby and Chelmsford.
</item 6>

<item 7>
Lichfield Cathedral
Lichfield Cathedral is situated in Lichfield, Staffordshire, England.

 It is the only medieval English cathedral with three spires.

 The Diocese of Lichfield covers all of Staffordshire, much of Shropshire and part of the Black Country and West Midlands.

 The 99th and current Bishop of Lichfield is Michael Ipgrave who was appointed on 10 June 2016.
</item 7>

<item 8>
St Chad's Cathedral, Birmingham
The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the Archdiocese of Birmingham and province of the Catholic Church in Great
Britain and is dedicated to Saint Chad of Mercia.

 Built by Augustus Welby Pugin and substantially complete by 1841, St Chad's is one of the first four Catholic churches that were constructed after the English
Reformation and raised to cathedral status in 1852.

 It is one of only four minor basilicas in England (the others being Downside Abbey, the National Shrine of Our Lady at Walsingham and Corpus Christi Priory,
this last now disused).

 St Chad's is a Grade II* listed building.

 The cathedral is located in a public greenspace near St Chad's Queensway, in central Birmingham.

 s of 2014 the Archbishop was Bernard Longley and the Dean Canon Gerry Breen.
</item 8>

<item 9>
St Mary de Lode Church, Gloucester
St Mary de Lode Church, Archdeacon Street, Gloucester GL1 2QT, is a Church of England church immediately outside the grounds of Gloucester Cathedral.

 It is believed by some to be on the site of the first Christian church in Britain.

 The church is in the Diocese of Gloucester and Grade I listed by English Heritage.

 It has also been known as "St. Mary Before the Gate of St. Peter", "St. Mary Broad Gate" and "St. Mary De Port".
</item 9>

<item 10>
Saint Michael the Archangel Church (Monroe, MI)
Saint Michael the Archangel Church (St. Michael Church) is located on the west side of the city of Monroe, Michigan along the River Raisin.

 It is home to 1,200 families and it is one of most important religious institutes in Monroe County.

 It was founded in the year 1852.

 The present building was built from 1866-1867.

 It is in the Archdiocese of Detroit.

 Its current priest is Rev. Phillip Ching.

 When the parish was first established, the mayor of Monroe palatial residence was remodeled as a temporary church.

 It was used as a church on the first floor and on the second it was used for the school.

 Later it would only be used as St. Michael School.

 Then in 1866 the cornerstone for the present church was laid.

 The large 187 foot steeple wasn't added until 1883.

 In 1874 the 3-story rectory was built east of the church.

 In 1918 the parish built the present building of St.
</item 10>

<item 11>
Brentwood Cathedral
The Cathedral of St Mary and St Helen is the Roman Catholic cathedral in the English town of Brentwood, Essex.

 It is the seat of the Diocese of Brentwood.
</item 11>

<item 12>
Chelmsford Cathedral
Chelmsford Cathedral in the city of Chelmsford, Essex, England, is dedicated to St Mary the Virgin, St Peter and St Cedd.

 It became a cathedral when the Anglican Diocese of Chelmsford was created in 1914 and is the seat of the Bishop of Chelmsford.
</item 12>

<item 13>
Ellis Gowing
Gowing was educated at Fort Street High School and the University of Sydney; and ordained in 1907.

 He began his career as a Curate at The Oaks, New South Wales, after which he served at Armidale Cathedral.

 Coming to England he was on the staff of St James the Less, Bethnal Green then domestic chaplain to the Bishop of Chelmsford from 1914 to 1917.

 He was vicar of Prittlewell from 1917 until his death; an honorary canon of Chelmsford Cathedral from 1921 to 1938 and Rural Dean of Canewdon from 1918 to
1938.

 He was given the Freedom of the County Borough of Southend-on-Sea in 1953.
</item 13>

<item 14>
St Paul's Cathedral
St Paul's Cathedral, London, is an Anglican cathedral, the seat of the Bishop of London and the mother church of the Diocese of London.

 It sits on Ludgate Hill at the highest point of the City of London and is a Grade 1 listed building.

 Its dedication to Paul the Apostle dates back to the original church on this site, founded in AD 604.

 The present cathedral, dating from the late 17th century, was designed in the English Baroque style by Sir Christopher Wren.

 Its construction, completed in Wren's lifetime, was part of a major rebuilding programme in the City after the Great Fire of London.
</item 14>

<item 15>
Godwin Birchenough
The Very Reverend Godwin Birchenough (27 October 1880, Macclesfield, Cheshire – 3 March, 1953) was the only son of Walter Edwin Birchenough and was the grandson
of John Birchenough, a prominent Macclesfield silk manufacturer.

 Godwin Birchenough, who was also a nephew of Sir Henry Birchenough, the President of the British South Africa Company, was educated at Rugby and Oriel College,
Oxford.

 Birchenough was ordained in 1905 and was Vicar of Moor Allerton between 1913 and 1921.

 He became an honorary Canon of Chelmsford Cathedral in 1933 and in 1941 became Dean of Ripon Cathedral, becoming Dean Emeritus in 1951.

 An eminent author, he was also vice chairman of the Additional Curates Society between 1934 and 1944.

 Godwin Birchenough married Edith, daughter of Ernest Keay in 1912, he died on 3 March 1953.
</item 15>

<item 16>
Dick Herrick
The Very Rev Richard William Herrick (3 December 1913 - 5 May 1981) was an eminent Anglican priest in the 20th century.

 He was educated at King Edward VI School Retford and Leeds University and was initially a civil servant.

 He was ordained after a period of study at the College of the Resurrection, Mirfield in 1940.

 he held curacies at Duston and Portsea, Portsmouth before being appointed Vicar of St Michael’s, Northampton in 1947, a post he held for a decade.

 He was then a Canon Residentiary of Chelmsford Cathedral until 1978 when he was appointed Provost of Chelmsford.

 He died in post.
</item 16>

<item 17>
Dean of Chelmsford
The Dean of Chelmsford is the head ("primus inter pares" – first among equals) and chair of the Cathedral Chapter, the governing body of Chelmsford Cathedral,
the Cathedral Church of St Mary the Virgin, St Peter and St Cedd.

 Before 2000 the post was designated as a provost, which was then the equivalent of a dean at most English cathedrals.

 The cathedral is the mother church of the Diocese of Chelmsford and seat of the Bishop of Chelmsford.

 The Dean of Chelmsford is also responsible for the Chapel of St Peter-on-the-Wall at Bradwell-on-Sea, founded by St Cedd, among the oldest church buildings in
regular use in England.
</item 17>

<item 18>
St Chad's College, Durham
St Chad's College is a recognised (independent) college of Durham University in England, founded in 1904 as an Anglican hall for the training of Church of
England clergy.

 The main part of the college is located on the Bailey, occupying nine historic buildings at the east end of Durham Cathedral.

 It neighbours Hatfield College to its north, while St John's College and St Cuthbert's Society are to its south.

 The college is named after St Chad of Mercia, a 7th-century bishop.
</item 18>

<item 19>
Diocese of Salisbury
The Diocese of Salisbury is a Church of England diocese in the south of England, within the ecclesiastical Province of Canterbury.

 The diocese covers most of Dorset (excepting the deaneries of Bournemouth and Christchurch, which fall within the Diocese of Winchester), and most of Wiltshire
(excepting a part in the north and Swindon).

 The diocese is led by the Bishop of Salisbury (Nick Holtam) and the diocesan synod.

 The bishop's seat is at Salisbury Cathedral.
</item 19>

<item 20>
Bishop's House, Birmingham
The Bishop's House in Birmingham, England was designed by Augustus Pugin as the residence of Thomas Walsh, the first Roman Catholic Bishop of Birmingham.

 It was situated opposite St Chad's Cathedral, on the corner of Bath Street and Weaman Street in Birmingham City Centre.
</item 20>
=== END ITEM id=9486f5ffd82ba751 ===

=== ITEM id=17eee4f72286d212 ===
Gold sentences and facts:
Sentence 0: of Montreal is an American experimental pop band from Athens, Georgia.
  Fact 0.0: of Montreal is an American band.
  Fact 0.1: of Montreal is an experimental pop band.
  Fact 0.2: of Montreal is from Athens, Georgia.
Sentence 1: Vib Gyor was a band that was formed in Leeds, England.
  Fact 1.0: Vib Gyor was a band.
  Fact 1.1: Vib Gyor was formed in Leeds, England.

Retrieved items:
<item 1>
Fallen (Vib Gyor song)
"Fallen" was the first single from the Leeds band Vib Gyor.

 It was first given limited release in July 2006, and has attained critical acclaim and a large amount of radio play on both sides of the atlantic.
</item 1>

<item 2>
Leeds band Vib Gyor took its name from rainbow colors ordered by wavelength. Its debut single “Fallen” (July 2006) gained acclaim and radio play. The Secret EP
(March 2007), recorded in Bath by Paul Corkett, includes a hidden instrumental; The White EP followed in November, recorded at Rockfield by Ken Thomas. Leeds
alternative-rock band Distortion Mirrors formed in 2011. Other releases include Edward Sharpe and the Magnetic Zeros’ 201
</item 2>

<item 3>
The Secret (Vib Gyor EP)
The Secret EP is the EP from the Leeds band Vib Gyor.

 It was released on 5 March 2007, and is the follow-up to their well-received debut single, "Fallen".

 It was recorded in Bath and produced by Paul Corkett.

 It also has a hidden fifth instrumental track - which the band recently revealed was called <:.

~.

:>
</item 3>

<item 4>
The White EP (Vib Gyor EP)
The "White EP" is a promo EP from the Leeds band Vib Gyor.

 It was first sold on their UK tour with American band Transfer and was released through their My Space page and official web-site on 13 November 2007.

 It is the follow-up to their The Secret EP.

 It was recorded in Rockfield studios in South Wales and produced by Ken Thomas.
</item 4>

<item 5>
Bloc Party
Bloc Party are an English indie rock band, currently composed of Kele Okereke (lead vocals, rhythm guitar, keyboards, sampler), Russell Lissack (lead guitar,
keyboards), Justin Harris (bass guitar, keyboards, saxophones, backing vocals) and Louise Bartle (drums, percussion).

 Former members Matt Tong and Gordon Moakes left the band in 2013 and 2015 respectively.

 Their brand of music, whilst rooted in rock, retains elements of other genres such as electronica and house music.

 The band was formed at the 1999 Reading Festival by Okereke and Lissack.

 They went through a variety of names before settling on Bloc Party in 2003.

 Moakes joined the band after answering an advert in "NME" magazine, while Tong was picked via an audition.

 Bloc Party got their break by giving BBC Radio 1 DJ Steve Lamacq and Franz Ferdinand's lead singer, Alex Kapranos, a copy of their demo "She's Hearing Voices".
</item 5>

<item 6>
Bullmoose
Bullmoose (aka Zach Dobbins) is a Canadian rock band formed in Elgin, Ontario in 1996.

 Three of the original members continue in the band, which today is based in Montreal.

 They include twin brothers Jeff Cowan (drums/vocals) and Seamus Cowan (bass/vocals) from Westport, Ontario and Eric Lawrance (guitar/vocals) from Delta,
Ontario, who launched the band when they attended school at Montreal.

 The band performs in the rock music genre, citing experimental influences of the late 1960s and early 1970s.
</item 6>

<item 7>
The V.I.P.s (band)
The V.I.P.s were a British R&B musical ensemble formed in Carlisle, Cumberland, (North West England) in late 1963, out of an earlier outfit known as The
Ramrods, who had formed in Carlisle in 1960.

 After a change of personnel in April 1967, the band changed their name to "Art", and released the album "Supernatural Fairy Tales".

 They also participated to a psychedelic bizarre album called "Featuring The Human Host And The Heavy Metal Kids" by a collective known as Hapshash and the
Coloured Coat, formed by Guy Stevens and an influential British graphic design and avant-garde musical partnership between Michael English and Nigel Waymouth.

 The musicians involved in that project were Mike Harrison on keys and vocals, Luther Grosvenor on guitars, Greg Ridley on bass and Mike Kellie on drums, as
well as performances by Stevens, English and Waymouth.

 It was the first time that the term "heavy metal" was ever used in music, even though that album had nothing to do with heavy metal music, being closer to
psychedelic music.
</item 7>

<item 8>
The Gorgeous
The Gorgeous were a Canadian metalcore band formed in the summer of 2003 in Montreal.

 The band formed with Dali Shaw on guitar, Julien Brousseau on Bass and Miguel Shaw on drums.

 The three played a few shows without a vocalist and quickly recruited Jordon Daniel.
</item 8>

<item 9>
This Mortal Coil
This Mortal Coil was a music collective led by Ivo Watts-Russell, founder of the British record label 4AD.

 Although Watts-Russell and John Fryer were technically the only two official members, the band's recorded output featured a large rotating cast of supporting
artists, many of whom were otherwise associated with 4AD, including members of Cocteau Twins, Colourbox, and Dead Can Dance.

 The project became known for its gothic, dream pop sound, and released three full albums beginning in 1984 with "It'll End in Tears".
</item 9>

<item 10>
Vib Gyor
Vib Gyor was a band that was formed in Leeds, England.

 The name was derived from the first letters of all the colours in the rainbow, in order from the shortest to longest wavelengths.
</item 10>

<item 11>
Clearview 77
Clearview 77 was a punk rock quartet hailing from Brooklyn, NY.

 Born in the summer of 1996, CV77 was the true definition of the "local" band.

 The band has played countless shows within the East Coast with acts like Face to Face, New Found Glory, Finch, Saves the Day, The Amazing Crowns, US Bombs, Big
Wig, Murphy's Law, Alkaline Trio, The Queers, GOB, and many more.

 In their 8-year existence the band managed to finish at the top of the charts and competitions for CMJ, Discmakers, Garageband.com, mp3.com, Jim Beam,
Loudenergy, had a song aired on CNN and Good Morning America, and added to college radio stations across the US.

 The band also finished in the top 10 in 92.3 FM K-ROCK' best unsigned band of 2000 contest.

 Clearview 77 have also been featured on multiple compilations with acts like NOFX, New Found Glory, Auto Pilot Off, Agnostic Front, Midtown, ALL, Saves the
Day, Down By Law, Circle Jerks, and many more.
</item 11>

<item 12>
Onyx (Cornish band)
The Onyx or Onyx is a psychedelic rock band formed in Wadebridge, Cornwall, UK in 1965.

 Out of the ashes of Rick & The Hayseeds the band came to be known as The Onyx Set, named after an Onyx ring owned by original band member Mike Black-Borow.

 After various changes in the line-up they shortened their name to The Onyx and the classic line-up was formed.

 The band members were: guitarist Alan Hodge, who had previously played with various local bands such as The Buccaneers and The Fabulous Jaguars, vocalist Tony
Priest, bassist Dick Bland, keyboard player Steve Cotton and drummer Roger Dell.
</item 12>

<item 13>
Morbo (band)
Morbo was a Mexican electronica/synthpop/ambient/alternative rock group formed by Juan Carlos Lozano.

 Lozano was one of the four founding members of Moenia, which originally included Juan Carlos Lozano as lead vocalist on 1997's debut album 'Moenia' and its
1998 companion remix album 'Moenia Mixes'.

 Despite the acclaimed success of 1997's Moenia and 1998's remix album, in itself a risky and previously-unheard of novelty in the Mexican music industry, and
due to disagreements between Lozano, Jorge Soto and Alejandro 'Midi' Ortega as to the creative route Moenia should take, Lozano decided to leave Moenia as
vocalist with original founding member Alfonso Pichardo returning as lead singer.

 Lozano then formed the perhaps less commercial, still synth-oriented, but more guitar-centered Morbo, whose musical vision first came to fruition in 2001's
eponymous "Morbo".
</item 13>

<item 14>
The Famines (band)
The Famines are a Canadian indie rock band formed in 2008 in Edmonton, Alberta, Canada now based in Montreal, Quebec, Canada.

 The two piece band uses a modern and minimalistic approach that draws comparison to mid 1970's protopunk and fuzzy garage rock.

The band name is meant to be a commentary on the continued feeling of emptiness and lacking in a society that is materially fulfilled.

 The band has two members, R. E. Biesinger on guitar and vocals, and Drew Demers on the drums.
</item 14>

<item 15>
Montreal Victorias
The Victoria Hockey Club of Montreal, Quebec, Canada was an early men's amateur ice hockey club.

 Its date of origin is ascribed to either 1874, 1877 or 1881, making it either the first or second organized ice hockey club after McGill University.

 The club played at its own rink, the Victoria Skating Rink in Montreal.

 The club was winners of the Stanley Cup in 1895 and held it except for a period in 1896 until 1899.

 The club remained amateur, splitting from the ranks of teams turned professional in 1908.

 The amateur hockey club was the first winner of the Allan Cup and continued in play until 1939 after its 65th season.

 The club often also fielded junior and intermediate teams.
</item 15>

<item 16>
Inkwell (band)
Inkwell is an indie rock band from Winter Park, Florida.

 They have released three full length albums and one EP, as well as a collaboration with former techno artist Floorboard.

 They are currently signed with One Eleven Records.

 The band consists of two members, Travis Adams, former frontman from My Hotel Year and Davey Pierce who has worked with of Montreal.

 The band recently performed a small tour with of Montreal along the east coast.

 Their most recent album "Rivers of Blood and Sadness, or Maybe Happy" was released on iTunes music store April 21, 2009.
</item 16>

<item 17>
Beasts of Bourbon
Beasts of Bourbon are an Australian alternative rock, blues rock band formed in August 1983, with James Baker on drums (ex-Hoodoo Gurus), Spencer P. Jones on
guitar (The Johnnys), Tex Perkins on vocals (Dum Dums), Kim Salmon on guitar and Boris Sujdovic on bass guitar (both ex-The Scientists).

 Except for mainstays, Jones and Perkins, the line-up has changed as the group splintered and reformed several times.

 Their debut album, "The Axeman's Jazz" (July 1984), was the best selling Australian alternative rock album for 1984.

 Their debut single, "Psycho", is a cover version of the Leon Payne original, and was the best selling Australian alternative rock single for that year.

 However the group disbanded by mid-1985 and each member pursued other musical projects.

 They reformed in 1987 and issued a second album, "Sour Mash", in December 1988 on Red Eye Records.

 According to rock music historian, Ian McFarlane, it "virtually redefined the parameters of guitar-based rock'n'roll.
</item 17>

<item 18>
OK Go
OK Go is an American rock band originally from Chicago, Illinois, now based in Los Angeles, California.

 The band is composed of Damian Kulash (lead vocals, guitar), Tim Nordwind (bass guitar and vocals), Dan Konopka (drums and percussion) and Andy Ross (guitar,
keyboards and vocals), who joined them in 2005, replacing Andy Duncan.

 The band is known for its often quirky and elaborate one-take music videos.
</item 18>

<item 19>
Of Montreal
of Montreal is an American experimental pop band from Athens, Georgia.

 It was founded by frontman Kevin Barnes in 1996, named after a failed romance between Barnes and a woman "of Montreal."

 The band is identified as part of the Elephant 6 collective.

 Throughout its existence, of Montreal's musical style has evolved considerably and drawn inspiration from numerous 1960s psychedelic pop acts.
</item 19>

<item 20>
Distortion Mirrors
Distortion Mirrors is an English alternative rock band, based in Leeds, West Yorkshire, England, and who was formed in 2011.
</item 20>
=== END ITEM id=17eee4f72286d212 ===
