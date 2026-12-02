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

=== ITEM id=e45eeb0d79de55e9 ===
Gold sentences and facts:
Sentence 0: Leqembi (lecanemab), developed by Eisai in collaboration with Biogen, was the first and only approved drug for Alzheimer’s in July 2023.
  Fact 0.0: Leqembi (lecanemab) was developed by Eisai.
  Fact 0.1: Leqembi (lecanemab) was developed by Eisai in collaboration with Biogen.
  Fact 0.2: Leqembi was the first approved drug for Alzheimer's in July 2023.
  Fact 0.3: Leqembi was the only approved drug for Alzheimer's in July 2023.
Sentence 1: Such developments will take years to realise, scientists caution, and a great deal needs to be done in the short term to deal with dementia.
  Fact 1.0: Such developments will take years to realise, according to scientists.
  Fact 1.1: Scientists caution that a great deal needs to be done in the short term to deal with dementia.

Retrieved items:
<item 1>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
"We do have the tools to end AIDS as a public health threat. We do have the biomedical interventions," she said. "The challenge is, how do we all get to that
point?"

Related: Could CRISPR cure HIV someday?

Medicines known as pre-exposure prophylaxis (PrEP) suppress the amount of HIV in a person's blood until it's undetectable. (Image credit: The Times /
Contributor via Getty Images)

From the first treatment to ending AIDS

The first, imperfect HIV treatment , AZT (azidothymidine), was approved in 1987. Nearly four decades and more than 40 million AIDS-related deaths later, we're
still hunting for a vaccine and a cure for HIV, but our treatments have dramatically improved.

"We've had really powerful treatments, really, since 1996, but they just get better all the time," Dr.
</item 1>

<item 2>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Truvada is the first approved PrEP (pre-exposure prophylaxis) treatment for those at risk of viral exposure. These work at very early stage of viral exposure
and have found high success when taken regularly in the pill form.

However, treatment resistance to ARTs from prior exposure is an increasing concern in HIV patients. Gilead’s Lenacapavir, approved last year, is a single-pill
treatment regimen for patients with multi-drug resistance to ART regimen. This formulation also addresses the pill burden with a single pill.

That said, by limiting viral replication, ARTs, by design, cannot cure or lead to remission of HIV. There is hope, though. By pinpointing a cohort of patients
whose viral load was under control with limited treatment, researchers have identified broadly neutralising antibodies or bNAbs as a potential cure for HIV.
Antibodies deal with viruses but fail to do so in HIV infection.
</item 2>

<item 3>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Diabetes

Antidiabetic treatment kicked off with the discovery of the first animal-made insulin around a century ago. From there, innovation brought forth insulin
synthesised from humans, synthetic insulins, longer and shorter acting insulins.

Apart from pills and the ever-reliable metformin, three leading categories operate in anti-diabetes. There are Dipeptidyl Peptidase IV inhibitors (DPP-IVs
Januvia/Janumet), Sodium-glucose Cotransporter-2 Inhibitors (SGLT2s Jardiance, Farxiga) and Glucagon-like peptide-1 receptor agonists (GLP-1RAs Trulicity,
Victoza, Ozempic).

GLP-1RA is inching over the other categories with improved glycemic control in clinical trials.
</item 3>

<item 4>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
One major limitation of the study is that it uses animal models that only represent certain aspects of disease and "do not present comorbidities or other
clinical diseases associated with aging, which are very common in Alzheimer’s patients," noted Desplats.

"Furthermore, the study was done under strictly controlled conditions that did not resemble the variety of people’s habits and environments," she added.

THE 8 BIGGEST ALZHEIMER’S DISEASE MYTHS — AND THE TRUTHS BEHIND THEM

The researchers hope that the public recognizes the importance of the circadian clock in regulating many aspects of health .

"Sustaining healthy sleep and eating habits that are more synchronized with the natural environment are vital in a society that is constantly exposed to food,
light and shift work," said Desplats.

Previous studies have supported this association between fasting and reduced Alzheimer’s risk.
</item 4>

<item 5>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
The US is the largest pharmaceutical market in the world. By virtue of its size, its ideal IP protection laws, and deep-pocketed insurers, most of the
cutting-edge innovation in pharma tends to be concentrated here. For investors and general readers alike, one should be abreast of the latest pharmaceutical
innovation taking place overseas. Will a weight loss pill be a reality? When will HIV be cured? What is the future of cancer treatments?

Indian investors can access growth in manufacturing, banking, commodity, services or even IT in Indian markets; but for cutting-edge tech and pharmaceutical
exposure, the US is the place to look to.

Here, we highlight the largest unmet needs in medicine currently being addressed by US Big Pharma, such as Merck, Gilead, Eli Lilly, and also by big players
based in Europe — Novo Nordisk and Roche.

We also lay down the basic framework for investing in or assessing US pharma and the stocks that are in focus currently.
</item 5>

<item 6>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
With frequent insulin injections being a primary complaint in diabetes treatment regimen, Novo Nordisk has also launched a pill version of its GLP-1RA,
Rybelsus.

HIV

From being a near-fatal prognosis, HIV is now a chronic condition with near-normal life expectancy. The first antiretroviral therapy (ART) started with
azidothymidine in the late 90s, which belongs to the nucleoside reverse transcriptase inhibitor (NRTI) class of medications. The current regimen is a
combination of NRTIs, nonnucleoside NRTIs (NNRTI), protease and integrase inhibitors and casts a heavy pill burden, apart from side effects. ART therapy is
focused on limiting viral replication at several levels of cell development. NNRTI and NRTI act at the cellular level, protease inhibitors work at the
maturation phase, integrase inhibitors at the integration phase of the viral lifecycle.
</item 6>

<item 7>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
Because fasting-mimicking diets can be done in longer periods, they can help the body go into higher levels of ketosis, Antoun noted, "which is wonderful for
the brain."

CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

(Ketosis, which is when the body burns fat for energy instead of glucose, has been shown to have cognitive benefits.)

"Prolonged fasting can also help with leaky gut, which then can aid the brain," added Antoun.

In addition, intermittent fasting can help to control blood sugar , which can slow down the progression of Alzheimer's, the doctor said.

Over the past several decades, there has been a steady increase in diagnoses of Alzheimer's disease, Antoun noted.

"However, when we are able to detect neurodegenerative conditions early, we can take positive steps that may slow the process and mitigate any major side
effects of the disorder," he said.
</item 7>

<item 8>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
It’s been proven that what people eat can help prevent or slow Alzheimer’s disease — but what about when they eat?

Participating in intermittent (time-restricted) fasting could lead to a reduced risk of cognitive deterioration, a recent study published in the journal Cell
Metabolism suggests.

Researchers at University of California San Diego School of Medicine adjusted the feeding schedule of certain groups of mice so that they only ate within
six-hour windows each day.

ALZHEIMER’S BLOOD TEST COULD HIT THE MARKET IN EARLY 2024, RESEARCHERS SAY

(This would be equivalent to 14 hours of fasting for humans, the researchers noted.)

Compared to a control group of mice that ate on demand, the fasting mice showed improvements in memory, were less hyperactive in the evenings and had fewer
sleep disruptions .

They also were shown to have less buildup of amyloid proteins in the brain, which is a hallmark of Alzheimer’s disease.
</item 8>

<item 9>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
In the long term, scientists also point to a number of recent developments which have raised hopes that it may be possible to tackle dementia more directly and
effectively. One major challenge they have faced is the problem of getting drugs to pass through the blood-brain barrier, which controls the movement of ions
and molecules from our bodies to our brains. That makes it difficult to get drugs into the central nervous system to tackle problems such as amyloid plaques.

“However, researchers are developing active transport methods for getting drugs across the blood-brain barrier,” said Mummery. “For example, we are now
exploring ways of helping drugs get into the brain much more efficiently, and that could have a major impact.”

Such developments will take years to realise, scientists caution, and a great deal needs to be done in the short term to deal with dementia.

“It is clear we have taken a step in the right direction but there is much more to do before we can have successfully dealt with these processes that are
happening to our brains,” said Thomas.
</item 9>

<item 10>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
cART therapies can suppress viral replication, but if the treatment is interrupted, "the dormant proviruses can reactivate, making a cure elusive,"
Herrera-Carrillo told Live Science.

CRISPR works by targeting and cleaving specific sequences of DNA from the genome; a "guide" leads CRISPR's famous "molecular scissors" to the targeted gene.
This either deactivates the gene or allows it to be removed and swapped for different DNA. Research groups believe this strategy could be effective in removing
latent HIV infections, because it can target the viral DNA embedded in the genome, rather than only stopping replication.

Using CRISPR for HIV gene therapy has shown promise in several test-tube studies, a 2020 review in The Journal of Clinical Investigation notes. Various groups
have been working to bring the therapies from test tubes to human patients — and that brings us to EBT-101.

Related: The world's 1st CRISPR therapy has just been approved.
</item 10>

<item 11>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
Didn’t take your meds? The Keep knows and can trigger a smartphone notification on your or a companion’s phone.

To the founders, Keep is more than just a secure box; it’s a solution to harm reduction and medication management.

I recently spoke with co-founder, president and chairman Philip Wilkins about the company’s journey from a preorder success story to finding an enterprise
offering by partnering with Canadian healthcare providers.

From cannabis to medicine

Wilkins is an earnest entrepreneur. Spend a few minutes with him, and it’s clear he’s passionate about solving the problem of safeguarding medicine.

This was the second time I spoke with him. The first was back In 2019 when his company won an innovation award at CES 2020. This award was later rescinded
because the device was marketed as a cannabis storage device. In 2019, going into 2020, the trade group hosting CES had a strict but convoluted stance on
cannabis products. Somehow, Keep Labs won an award.
</item 11>

<item 12>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
However, with a “traditional” approval for Eisai-partnered lecanemab for Alzheimer’s (compared to accelerated approval for adacanumab), Biogen has the first
approved treatment, putting adacanumab on the backburner.

Cognitive function improvement is a critical marker for Alzheimer’s treatment and lecanemab delivers lower degeneration compared to placebo on this count. The
treatment reduced clinical decline by 27 per cent at 18 months on clinical dementia scoring and on daily living scale delivered a 37 per cent improvement
compared to placebo. As is evident, the development is satisfactory but a lot more progress is left to be made on Alzheimer’s treatment curve.

Takeaways for Investors

Analysing pharma stocks in the US rests on three factors: drugs about to expire, drugs in ramping up stage and the pipeline.
</item 12>

<item 13>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Oncology

From plain chemotherapy, to surgery, to radiation and now immunotherapy, cancer treatment has come a long way. Immunotherapy, as the name suggests, is a
pharmaceutical way of using the body’s immune system to eradicate cancer cells.

Pembrolizumab (Keytruda) approved in 2014 is the first major Monoclonal anti body or mAB from Merck. The product has raked in approvals for several cancers and
has generated $20 billion in sales in 2022. This works by helping T-cells find and attack cancer cells. The PD-1 protein on T-cells is deactivated by PD-L1
protein found on the surface of a cancerous cell.
</item 13>

<item 14>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
It took 10 years for Mike Mackenzie-Smith to get a diagnosis of young-onset Alzheimer’s.

Another grim illustration of the problem facing patients is provided by Graeme Armstrong. His wife, Trina, began having trouble recognising faces and reading
telephone numbers in 2006 and was told, after a CT scan three years later, that she had probably had a stroke – although her symptoms did not suggest such a
diagnosis. It took another three years before she was diagnosed with posterior cortical atrophy, a rare variant of Alzheimer’s disease that affects the way the
brain interprets information from the eyes.

“Had we had an accurate diagnosis four years earlier, Trina could have been placed on the correct medication, which may have been more effective and helped her
day to day,” Armstrong said.

One solution sought by doctors involves the creation of blood tests which could pinpoint the disease quickly and effectively. “These are under research, but we
are several years away from having them in widespread use,” said Thomas.
</item 14>

<item 15>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
Based on these findings, Longo recommends that people talk to their neurologist about considering fasting-mimicking diets and other nutrition-based approaches
in support of standard-of-care drugs and therapies.

"Especially for Alzheimer’s disease, for which pharmacological interventions have had very limited efficacy, it will be very important to continue to study
fasting-mimicking diets and other dietary interventions that can make drugs more effective," he added.

Desplats, lead author of the UC San Diego study, told Fox News Digital that Longo’s studies are on a similar track, demonstrating the connection between
metabolism, fasting and brain health.

"The main difference is that we tested an approach that does not require calorie reduction, which may be more sustainable and safer for older people whose
metabolisms are already impacted by aging changes," she said.

COLORADO WOMAN WITH ALZHEIMER’S IS STILL VIBRANT AFTER MORE THAN 4 YEARS: ‘I REFUSE TO SURRENDER’

Dr.
</item 15>

<item 16>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
While biosimilar launches will impact Keytruda’s sales in 2028, the rate of decline may be lower owing to strong physician preference for Keytruda.

Another important aspect to consider is the pipeline valuation. Here’s an example of how it is done. For instance, Biogen (and Eisai’s) Leqembi for Alzheimer’s
(AD) is expected to generate peak sales of $7 billion by 2030. It has announced a list price of $26,500 for annual course and we assumed 50 per cent rebate to
insurers on average here.
</item 16>

<item 17>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Considering the 6 million patients in AD in the US, assuming 50 per cent are mild to moderate (applicable group according to FDA label) and 15 per cent on
treatment by year 7, the drug alone can rake in $12 billion (halved to account for Eisai’s share) by 2030 in cumulative sales for a company whose market cap is
$33 billion trading at 14 times FY24 EPS.
</item 17>

<item 18>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
The researchers hope that these findings will lead to human trials.

The goal is to obtain funding to start a pilot study of patients next year.

"Accessible interventions like this have great translational potential, as they are available and are usually very well-tolerated," Desplats said.

The goal is to obtain funding to start a pilot study of patients next year.

"This may have special importance for the elderly , as time-restricted eating does not require limitation in calories or change in the diet, but may offer
important benefits ranging from metabolic and sleep regulation to potential cognitive improvement."

TIME-RESTRICTED EATING NO MORE BENEFICIAL THAN CALORIC RESTRICTION IN OBESE PATIENTS, STUDY SAYS

Adopting a new dietary pattern should not be a replacement for medical care , however, as Desplats emphasized the importance of patients' discussions about
options with their clinicians.
</item 18>

<item 19>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
The researchers could not assess whether the condition was temporary or permanent.

Compared to another weight loss drug , bupropion-naltrexone, those who took a GLP-1 agonist were 3.67 times more likely to develop stomach paralysis, had a 9.09
times higher risk of pancreatitis and were 4.22 times more likely to have bowel obstruction.

OZEMPIC, WEGOVY AND ALL THOSE CRAZY, VIVID DREAMS: IS THERE A CONNECTION?

For the cases of stomach paralysis, the researchers could not assess whether the condition was temporary or permanent.

"There are reports from other journalists where they have met patients whose symptoms have not gone away despite stopping the drugs," study co-author Dr. Mahyar
Etminan, associate professor in the Departments of Ophthalmology & Visual Sciences and Medicine at UBC, told Fox News Digital.

There are medications that can be used to help with the condition, he added.
</item 19>

<item 20>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
This comprehensive, multi-layered approach to security ensures that patient information remains confidential and secure at all times.”

Wilkins added that its encryption keys are generated on the fly within their production environment and securely stored. No individual has direct access to the
keys. Data is transmitted using TLS 1.3 encryption, while data at rest is secured with AES-256 encryption. User passwords undergo hashing with PBKDF2 utilizing
SHA256. The company uses automated tools such as Scan Hawk and Synk to test its security and provide code vulnerability assessments. He notes that their code is
subject to peer reviews, and the company uses the Coalition Cybersecurity and Stendard to provide a final layer of external review.

It’s worth applauding Keep Lab’s security and privacy measures. The above shows a company that’s proud of its efforts and is comfortable making them public.

Cooling meds is next for Keep

With its first product shipping to consumers, Keep Labs is exploring raising capital at the end of 2023 or early 2024.
</item 20>

<item 21>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
"Novo Nordisk stands behind the safety and efficacy of all of our GLP-1RA medicines when used consistent with the product labeling and approved indications."

CLICK HERE TO GET THE FOX NEWS APP

Novo Nordisk continued, "With respect to the study, as the authors acknowledge, the study has limitations, including potential confounding by indication and by
other factors."

The company added, "It is also important to note that the study analyzed data collected during the period between 2006 and 2020. During this time, Wegovy was
not on the market; Saxenda was first approved in December 2014. In addition, Victoza was FDA-approved in January 2010 and Ozempic was FDA-approved in December
2017."

Daniella Genovese of Fox News Digital contributed to this report.
</item 21>

<item 22>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
“Meanwhile, we have got to get the NHS to a state where it is much more focused and better organised in getting better and earlier dementia diagnoses. That will
be crucial in our battle against the condition.”

Mummery agreed: “By the time you have dementia, you will have had Alzheimer’s disease developing in your brain for at least 20 years. Dementia is the latest
stage; we need to pick up signals much earlier. So we need to be thinking about how to diagnose people at the very earliest stages of disease, when they may
only have very, very subtle symptoms.

We are now exploring ways of helping drugs get into the brain much more efficiently, and that could have a major impact Cath Mummery

“Our current service isn’t good for doing that, and we need to develop brain health clinics where we can pinpoint the disease much earlier, then help to build
resilience against dementia in a patient when it is only in a very early stage.”
</item 22>

<item 23>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
The company has raised $2.18 million from venture capital sources, including StartUp Health’s Transformer Fund, Plug and Play Tech Center, Onbelay Capital and
001 Ventures.

Angels have helped Keep Labs along the way, too. The company’s advisory board includes former IBM Watson head Michael Rhodin.

“We’ve got a lot of contracts we’ll be announcing over the next several months, which is super exciting,” Wilkins said. “And then after that, it’s the launch of
our second-gen product, which is the same as the original, except it’s got a cooling device.”

He explained that nearly 50% of the drugs in the FDA pipeline require cooling: “Ozempic is a great example, and people are keeping it in their fridge, next to
their butter, and we’ve heard from customers and enterprise partners that [adding cooling] could be a huge win.”

Until then, the company’s first-generation product is available from Keep Labs’ website. It comes in black and white and costs $299.
</item 23>

<item 24>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
Joseph Antoun, CEO and chairman of the nutritech company L-Nutra in California, was also involved in the USC study.

"In these studies, mice fed the fasting-mimicking diet showed improved cognitive performance, motor learning and both short- and long-term memory, and promoted
the growth of new neurons in the brain," he told Fox News Digital via email.

"Fasting-mimicking diets have the potential to drastically reduce many aging and disease risk factors by reducing neuroinflammation or superoxide production in
the brain."

Fasting can help the brain function in a myriad of ways, said Antoun.

"Fasting decreases pro-aging factors that are secreted after we eat, which can slow down the aging of the brain," he told Fox News Digital in an emailed
statement.

Time-restricted eating can also improve the quality of sleep, he noted, which can help the brain recover better.
</item 24>

<item 25>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
Scientists have been experimenting with how to use CRISPR to treat and potentially cure HIV since the gene-editing tool was developed.

In an ongoing clinical trial , researchers are testing whether just one dose of a new gene therapy that might effectively cure human immunodeficiency virus (
HIV ) infections is safe in humans.

The therapy, named EBT-101, involves using CRISPR-Cas9 gene editing to treat HIV. This potential treatment strategy has been studied in animal models since the
development of CRISPR-Cas9 in 2012. However, this is the first time such a gene-editing treatment for HIV has been tried in humans. The latest data from the
trial suggest that EBT-101 is safe at the doses tested, but we don't yet know if it cures HIV.

According to the United Nations Programme on HIV/AIDS (UNAIDS) , approximately 39 million people globally were living with HIV in 2022, and there were about
630,000 AIDS-related deaths that year, making HIV a continued public health burden.
</item 25>

<item 26>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Treatment regimens are now not just restricted to glycemic control. Novo Nordisk’s Semaglutide, a leading GLP-1RA regimen, has shown in studies that it can
reduce an adverse cardiovascular event by 20 per cent in overweight patients. In Type-2 diabetes patients, Sema’s study to show improved outcomes in chronic
kidney disease was successful even on interim analysis.

Semaglutide, branded as Wegovy, showed a 17-18 per cent weight loss sustained over 68 weeks’ trial for obese patients treated with Wegovy. This has created a
flutter as Pfizer, Eli Lilly and others have joined the race in the category.

Convenience is another important dimension on which anti-diabetes treatments place a significant weight. Once-a week insulin, Ozempic, has been approved and
once-a-week long-acting basal analogue is in the works.
</item 26>

<item 27>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
The goal of the restricted eating is to restore the circadian rhythm, the researchers said, which could help counteract the numerous disruptions that
Alzheimer’s patients face when it comes to sleep and schedule-related confusion.

HIDDEN BELLY FAT COULD SIGNAL ALZHEIMER’S DISEASE RISK 15 YEARS BEFORE SYMPTOMS SHOW UP, STUDY FINDS

"Our study emphasizes the power of feeding timing in aligning the circadian clock and its impact on the brain," said senior study author Paula Desplats, PhD,
professor in the Department of Neurosciences at UC San Diego School of Medicine, in a statement to Fox News Digital.

"We were hopeful to see some improvements in pathology, but did not expect such profound effects in reducing plaques and inflammation and improving memory," she
went on.

"The effects of time-restricted feeding on lower amyloid pathology were also measurable in blood using markers found in the clinic, which was another important
finding."

The researchers hope that these findings will lead to human trials.
</item 27>

<item 28>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
During prolonged periods of fasting, cells undergo a process called autophagy, which involves removing and recycling damaged cellular components, Antoun said.

CLICK HERE TO GET THE FOX NEWS APP

"This process is essential for maintaining proper cellular function and can help protect the brain from neurodegenerative diseases such as Alzheimer’s," he
explained.

More than six million Americans of all ages have Alzheimer's, and every 67 seconds, someone in America develops the disease, according to the Alzheimer’s
Association.
</item 28>

<item 29>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
Additionally, experts told Live Science that even though the ongoing trial hints that the therapy has a positive safety profile, we still don't know whether one
dose can effectively target latent HIV cells and whether it can control HIV in humans.

"It is crucial to approach this with caution," Herrera-Carrillo said. "While optimism about being on the right track is justified, it's important to recognize
the substantial work that still needs to be done."

The clinical trial will next test additional doses of EBT-101 for safety and then determine whether the virus stays suppressed when patients are taken off cART.
cART therapies pump the brakes on HIV replication, so the only way to determine whether the latent cell reservoirs have been disabled is to temporarily lift
those brakes.

Interruptions to HIV treatment are necessary to determine whether a patient is in remission — as has occurred in the few people cured of HIV — but in general,
purposeful treatment interruptions have been debated due to their inherent risks.
</item 29>

<item 30>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
This comes after several failed attempts, and one controversial false start in the recent years.

Alzheimer’s disease is characterised by amyloid beta deposits on brain cells leading to shrinking and loss of cognitive abilities. Despite a clear marker of
amyloid plaques and a target area to work on, pharma companies failed to address plaque removal or a statistical improvement in cognitive functioning after
plaque removal, till the recent approval. Pfizer, Eli lilly, Merck and many others faced failure in the space. The amyloid theory itself was in question.

Biogen’s adacanumab had a peculiar start. The company itself stopped development in 2019, but it surprisingly pursued a high-dose study into 2021. Later, FDA
approved adacanumab with an accelerated approval for high-dose version, which faced sharp criticism. Three advisers resigned over the approval of the drug that
could have cost $56,000 per annum to administer.
</item 30>

<item 31>
Fasting could reduce signs of Alzheimer’s disease, studies suggest: ‘Profound effects’ (FOX News - Health, 2023-12-06T11:25:40+00:00)
Previous studies have supported this association between fasting and reduced Alzheimer’s risk.

Last year, a study led by the USC Leonard Davis School of Gerontology in Los Angeles also found that mice that followed a fasting diet showed lower levels of
"plaques and tangles" in the brain, reduced brain inflammation and better performance on cognitive tests.

"Cycles of a fasting-mimicking diet (FMD) had strong effects against Alzheimer’s symptoms in two different types of Alzheimer’s mouse models," the lead author
of that study, USC biogerontologist Dr. Valter Longo, told Fox News Digital.

"Fasting decreases pro-aging factors that are secreted after we eat, which can slow down the aging of the brain."

"In mice, the effects of FMD cycles were very strong and wide, meaning they affected both learning and memory and also Alzheimer’s pathology peptides/proteins
(amyloid and tau)."
</item 31>

<item 32>
Ozempic, Wegovy may be linked to stomach paralysis and other digestive issues in large-scale study (FOX News - Health, 2023-10-07T09:30:42+00:00)
CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

In August, a Louisiana woman sued Novo Nordisk, the manufacturer of Ozempic and Wegovy, and Lilly, which makes another GLP-1 agonist, Mounjaro, claiming that
the companies "downplayed the severity of gastrointestinal events caused by Ozempic and Mounjaro — never, for example, warning of the risk of gastroparesis
(‘paralyzed stomach’) or gastroenteritis."

The woman, who used Ozempic for more than a year before switching to Mounjaro last month, alleged she was "severely injured as a result" of using both drugs,
the suit stated.

In a statement at the time, a spokesperson for Novo Nordisk told FOX Business that gastrointestinal events "are well-known side effects of the GLP-1 class" and
"are mild to moderate in severity and of short duration."
</item 32>

<item 33>
Could CRISPR cure HIV someday? (Live Science: The Most Interesting Articles, 2023-11-30T21:34:30+00:00)
Related: The world's 1st CRISPR therapy has just been approved. Here's everything you need to know

HIV infects immune cells in the body. (Image credit: KATERYNA KON/SCIENCE PHOTO LIBRARY via Getty Images)

All about EBT-101

According to a recent presentation at the annual meeting of the European Society for Gene and Cell Therapy in Brussels, EBT-101 uses multiple guides to target
multiple sites in the genome and snip out large sections of latently integrated HIV DNA. This stops HIV from replicating.

Kamel Kahlili , a professor of neurovirology and gene editing at Temple University and co-founder of Excision BioTherapeutics , has been working with the
company to develop EBT-101 for a decade. In 2020 and 2023 , Khalili and his team published reports that showed that EBT-100, a precursor to EBT-101, safely
targeted and removed HIV DNA in infected primates.
</item 33>

<item 34>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
People in Britain could benefit from a key medical breakthrough next year. They may be given access to the first drugs ever developed to slow the impact of
Alzheimer’s disease.

The first of these medicines – lecanemab – was recently approved in the US and Japan, where treatments using it have already been launched. A second drug,
donanemab, is expected to follow soon, and next year it is anticipated that the UK medical authorities will consider both of them for approval in Britain.

The prospect has raised hopes that, after years of effort, scientists may be closing in on ways to directly tackle the UK’s dementia crisis. About a million
people are living with the condition in this country, and this is expected to rise to about 1.7 million by 2040 – with potentially grim consequences. Last year
dementia took the lives of 66,000 people in England and Wales, and it is now the leading cause of death in Britain, with Alzheimer’s accounting for two-thirds
of cases.
</item 34>

<item 35>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
With positive impact on non-glycemic aspects as well including weight loss, cardiac events and kidney functions, GLPs will witness more product innovation and
R&D commitment in the short term.

GLP-1 is a normal peptide released by the intestine in response to a meal. This binds to GLP-1 receptors in the pancreas and activates insulin production, which
is impaired in Type-2 diabetes patients. GLP-1 receptor agonists are external agents that bind to the GLP-1 receptors and elevate insulin secretion by the
pancreas. But, GLP-1 receptors are also found in kidney, lung, heart, skin, immune cells, and several other tissues. This allows GLP-1RA to attain a multi-modal
result, which improves cardiac and renal outcomes, and aids weight loss slower gastric emptying by binding to intestinal receptors. This feature separates
GLP-1RA from other modes.

Treatment regimens are now not just restricted to glycemic control.
</item 35>

<item 36>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
Somehow, Keep Labs won an award. Eventually, someone at the CTIA noticed Keep Labs’ marketing and pulled the prize. This set off a firestorm, eventually leading
the CTIA to soften its stance on cannabis-adjacent products — after all, cannabis is legal in Nevada, where CES is held.

This experience has had a lasting affect on Keep Labs. Look at the website. Cannabis is not mentioned. The Keep is now marketed with the catch-all term
“medicine.”

“Cannabis is still there,” he said, noting that the company is still on the same mission of harm reduction. “Cannabis was a great way to start a conversation
because everyone wants to talk about cannabis, but no one wants to talk about getting high.”

By simply saying “medicine,” the company feels like it found a good middle ground with its messaging. As Wilkins told me, Google and Meta heavily restrict the
term “cannabis” in advertising, which limits the marketing reach of such devices as Keep.
</item 36>

<item 37>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
Viral-load tests are expensive, though, so proxy measures — such as a urine test Gandhi and colleagues designed to track ART levels — could help fulfill the
same purpose cheaply.

In addition, an estimated 25% of people stop ART treatment, sometimes for six months or more, often because they face stigma, can't get to the clinic or can't
afford treatment. These individuals, many of whom come from vulnerable populations, represent a growing proportion of the AIDS cases seen in hospitals.

"That is preventable and avoidable and really represents a failure on many levels," Sharma told Live Science. "But the failure isn't really the drug itself."
It's a failure of the support system that could keep people on ART, she said.

Related: HIV may hide out in brain cells, ready to infect other organs

Success stories and further work

Despite the hurdles, some countries are well on their way to meeting UNAIDS' goals.
</item 37>

<item 38>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Another route of targeting cancer cells is CAR-T therapies. From the blood drawn from the patient, T-cells are isolated and collected. Chimeric antigen
receptors (CAR), which can affect cancer cells, are then induced in these T-cells. This is done by infecting them with a nullified virus that is engineered to
generate CARs. Such cells are cultured to multiply and then reinfused into the patient’s blood stream. For instance, leukemia and lymphoma cancers have CD-19
markers, which are targeted by the CAR-T cells and then they do their job of destroying the cancer cells. This segment has also witnessed significant M&A with
Celgene acquiring Juno Therapeutics for $9 billion and Gilead acquiring Kite Pharma for $12 billion.

These novel approaches may also address the shortcomings in hematological cancers (blood) which have not faced as much success as in solid cancers.
</item 38>

<item 39>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
The pipeline will address NASH (untreated liver disease), hematology and other non-diabetic areas as well.

Abbvie, despite Humira’s patent loss by end 2023 ($22 revenue billion in 2022) will continue to be powered by Rinvoq and Skyrizi in autoimmune, apart from deep
pipeline assets. The Allergan acquisition, funded out of the cash flows from Humira as a replacement for Humira, can cushion the patent loss to an extent.

Analyst focus for Merck (12 times FY24 EPS) will start shifting to Keytruda’s likely patent loss in 2028. Despite the overhang, investors can accumulate the
stock on dips. The deep pipeline powered by Keytruda combinations in immunology, ADC and other cancers, and the balance sheet strength should support Merck’s
stock.
</item 39>

<item 40>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
Both drugs are to be considered for approval in the UK next year. The Medicines & Healthcare products Regulatory Agency (MHRA) will first decide if they are
safe and effective, then the National Institute for Health and Care Excellence (Nice) will rule on whether they offer value for money.

Both medicines are expensive – lecanemab costs about $25,000 (£19,700) a year – and are given by regular intravenous infusions. “That is a challenge from a
health-service point of view, because you need to find the space and time to put someone in an infusion suite to treat them,” added Thomas.

However, the main problem facing doctors is the difficulty involved in pinpointing dementia not just in its early stages but even in its later phases. Most
cases are first presented to GPs, who will then refer patients to memory clinics for a dementia test. However there are long waiting times – up to two years on
average – for appointments at these centres.
</item 40>

<item 41>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Antibodies deal with viruses but fail to do so in HIV infection. By engineering bNAbs in a manner similar to mABs for cancer or vaccines (where antibody
reaction to neutered virus generates immune protection), HIV cure may be on the horizon.

Gilead’s several Phase-2 programmes with ART combination are in progress. Studies as recently as February 2023 presented proof of concept — 90 per cent
participants showed virological suppression at 26 weeks. Incidentally, Gilead’s Sovaldi and Harvoni were the first cures for Hepatitis C. The World Health
Organization (WHO) aims to eradicate the virus by 2030.

Alzheimer’s

The degenerative disease of the brain has proved to be a difficult challenge for pharmaceutical companies. Leqembi (lecanemab), developed by Eisai in
collaboration with Biogen, was the first and only approved drug for Alzheimer’s in July 2023.
</item 41>

<item 42>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
For instance, the number of people taking PrEP pills rose more than tenfold from 2019 to 2022. But cabotegravir, a potential game changer, is not yet widely
used due to its high cost — $3,700 per dose in the U.S. The drug's nonprofit price will be around $30 a dose, the drug's maker recently told the South African
news outlet Bhekisisa , and generic versions will be manufactured in coming years . But the current high price means HIV programs have yet to fold cabotegravir
into their budgets, Landovitz said.

"There's still not a drop of cabotegravir to be had anywhere in Africa," where some of the highest rates of new HIV infections occur, Abdool Karim said.

And regardless of the type of ART they take, a patient should have their viral load checked regularly . In 2022, 21 million people underwent routine viral-load
testing, up from 6 million in 2015.
</item 42>

<item 43>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
Keytruda and Opdivo (from Bristol-Myers Squibb) that target PD-1 and Tecentriq (a PD-L1 inhibitor by Roche) can stop T-cells from switching off — by blocking
the PD-1/PD-L1 interaction between a cancer cell and a T-cell. This allows for normal immune action on cancer cells.

However, mABs have not had a high success rate. Treatment-resistant patient cohorts to mABs stood considerably high at 70-80 per cent.

Combining the chemo route of toxicity and mABs’ targeted actions on cancer cells are Antibody Drug Conjugates or ADCs. These rely on an mAB to target cancer
cells and then release the cytotoxin into the cancer cells. The link to join the mAB and the toxin makes ADCs a three-part drug.
</item 43>

<item 44>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
The link to join the mAB and the toxin makes ADCs a three-part drug.

The three parts involved in this process, along with the fact that several mABs are available, have opened the ADC market. Compared to mABs, ADC market is
dominated by smaller players. Gilead acquired Immunomedics for $20 billion for its leading ADC - Trodelvy; Roche’s leading drug trastuzumab (Herceptin) for
breast cancer is now paired with a cytotoxin and branded as Kadcyla, which is expected to generate peak sales of $3-4 billion over the next two years. Merck
paid $4 billion in upfront payments to Daiichi Sankyo to collaborate on ADC. The US FDA has approved 10 ADCs for cancer treatment, and more than 80 ADCs are
under clinical trials.

Another route of targeting cancer cells is CAR-T therapies.
</item 44>

<item 45>
We could end the AIDS epidemic in less than a decade. Here's how. (Live Science: The Most Interesting Articles, 2023-12-01T12:00:17+00:00)
That's partly because kids aren't typically included in initial clinical trials for treatments, so there are relatively few child-friendly formulas, Abdool
Karim said. The preferred treatment for children, a tablet that dissolves in water , was just approved in 2021 and has been adopted only recently in many
countries . However, most other HIV drugs for kids taste bad, are difficult to swallow or must be taken several times a day, UNAIDS notes , so improving these
formulations could make their HIV regimens easier to maintain.

Long-acting ART options — meaning those that don't require daily pills — are nonexistent for children under 12, Gandhi said. To help make long-acting ART
suitable for young children, the National Institutes of Health is supporting research into how to best adapt drugs approved for adults, she noted. But that
grant opens in 2024, so it's unclear if it could make a dent before 2030.
</item 45>

<item 46>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
“It has been a very long, hard road, but finally we have something positive to look at. That is very welcome.”

Alzheimer’s disease is triggered by the buildup of a protein called amyloid in the brain, although symptoms may not appear for decades after this accretion has
started. Scientists have tried for more than 20 years to find ways to stop amyloid from forming these plaques, in the hope this would stop the progression of
the disease.

Lecanemab, which is produced by Japanese pharmaceutical company Eisai, and donanemab, produced by Eli Lilly of the US, are the first medicines to achieve this
aim – though they only slow but do not ultimately halt the disease’s progression.

Graeme Armstrong with wife Trina, who has a rare form of Alzheimer’s.

Both drugs are to be considered for approval in the UK next year.
</item 46>

<item 47>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
However there are long waiting times – up to two years on average – for appointments at these centres.

In addition, diagnosing Alzheimer’s and other forms of dementia is usually based on pen-and-paper tests, followed by lumbar punctures and brain scans before a
final diagnosis.

About 65% of cases are confirmed this way. The remaining third of dementia cases are never diagnosed. Yet patients can only expect to receive treatments –
including the new drugs – if their condition is identified.

Eleanor Mackenzie-Smith’s father, Mike, has young-onset Alzheimer’s. His first symptoms were spotted 17 years ago, when Eleanor was 11. “However, it took over
10 years from the start of his symptoms and four separate tests between 2009 and 2017 to get my dad’s final diagnosis, when he was 65. It was distressing not
knowing what was happening. Too many families, like mine, have had to watch as dementia takes hold of our loved ones while we are left without a diagnosis and
the support and access to treatments.”
</item 47>

<item 48>
Merck, Novo Nordisk, Gilead, Biogen and more: Here are the investment opportunities in global Big Pharma (Business Line, 2023-11-18T14:00:36+00:00)
With sharp fall post genericisation, drugs about to expire will be a major overhang for any company, without a portfolio in ramping up stages. Pipeline products
cannot really offset absence of products in ramp-up stage, as pipeline assets are given lower probabilities of success. Generally, Phase-I/II/III assets get
10/20/50 per cent probability of success.

So a good pharma stock should have low impact from expiries and fairly distributed pipeline. Along such lines, we earlier recommended Novo Nordisk (+140 per
cent since July-21) and Abbvie (+27 per cent since Oct-21). We reiterate the recommendation on two stocks which are now trading at 31 times and 12 times FY24
earnings.

Novo Nordisk, with sales ramp-up in weight loss, pill format and weekly injections of GLP-1RA, is well poised to grow even now.
</item 48>

<item 49>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
Until now doctors have only been able to prescribe medicines that help patients manage their symptoms, so the arrival of the first drugs that treat the actual
cause of the condition has been welcomed – although experts have warned that their use should be treated with some caution.

After decades of research, these are the first drugs to improve patients’ lives directly. If nothing else, they suggest we’re on the right road to tackling
Alzheimer’s

“The new drugs slow down the development of Alzheimer’s by six months to a year and are useful only for those in the early stages of the condition, so they are
certainly not miracle medicines,” said David Thomas, head of policy at Alzheimer’s Research UK.

“However, after decades of research, they are the first to improve patients’ lives directly, and that is a justifiable cause for excitement. If nothing else,
they suggest we are probably on the right road to tackling Alzheimer’s.”

This point was backed by neurologist Cath Mummery, of the Dementia Research Centre at University College London.
</item 49>

<item 50>
New Alzheimer’s drugs bring hope of slowing disease for UK patients (The Guardian, 2023-12-17T10:00:23+00:00)
“It is a challenge, and a very important one.”
</item 50>
=== END ITEM id=e45eeb0d79de55e9 ===
